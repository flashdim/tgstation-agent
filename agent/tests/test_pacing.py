import asyncio
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

from app.pacing import (
    DEFAULT_BREAKER_BASE_SECONDS,
    DEFAULT_BREAKER_MAX_SECONDS,
    DEFAULT_BREAKER_THRESHOLD,
    DEFAULT_TPM_BILLING_RATIO,
    DEFAULT_TPM_BUDGET,
    DEFAULT_TPM_RESERVE_MODE,
    DEFAULT_TPM_WINDOW_SECONDS,
    FailureBreaker,
    TpmPacer,
    estimated_turn_tokens,
    pacing_from_environment,
)
from app.protocol import Action, TickRequest
from app.provider import ProviderConfigurationError, ProviderError
from app.service import AgentService, SessionStore

ADAPTER = TypeAdapter(Action)
RADIO = {"type": "say_radio", "channel": "Common", "message": "A new message"}
PACING_ENV = (
    "LLM_TPM_BUDGET",
    "LLM_TPM_WINDOW_SECONDS",
    "LLM_BREAKER_THRESHOLD",
    "LLM_BREAKER_BASE_SECONDS",
    "LLM_BREAKER_MAX_SECONDS",
    "LLM_TPM_RESERVE_MODE",
)


def tick(number, **changes):
    return TickRequest.model_validate({
        "tick_id": number,
        "round_id": "pacing-test",
        "laws": [],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        # Distinct camera per tick: identical context would short-circuit at
        # TickDiff.should_skip before the pacing gate is ever reached.
        "camera": {"area": "Bridge", "x": number, "y": 2, "z": 1},
        **changes,
    })


class FakeClock:
    def __init__(self, start=1000.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Provider:
    """Minimal action provider with optional measured usage and failure injection."""

    def __init__(self, prompt_tokens=None, failures=0):
        self.last_usage = {"prompt_token_count": prompt_tokens} if prompt_tokens else {}
        self.failures = failures
        self.calls = 0

    async def generate(self, messages):
        self.calls += 1
        if self.calls <= self.failures:
            raise ProviderError("synthetic failure")
        return [ADAPTER.validate_python(RADIO)]


@pytest.fixture(autouse=True)
def clean_pacing_env(monkeypatch):
    for name in PACING_ENV:
        monkeypatch.delenv(name, raising=False)


# --- TpmPacer -------------------------------------------------------------


def test_pacer_admits_until_window_full_and_never_overbooks_on_decline():
    pacer = TpmPacer(budget_tokens=100, clock=FakeClock())
    assert pacer.admit(60)
    assert pacer.used() == 60
    assert not pacer.admit(50)  # 60+50 exceeds budget: declined, nothing reserved
    assert pacer.used() == 60
    assert pacer.admit(40)  # exactly at budget still fits
    assert pacer.used() == 100
    assert not pacer.admit(1)


def test_pacer_window_rolls_and_frees_capacity():
    clock = FakeClock()
    pacer = TpmPacer(budget_tokens=100, window_seconds=60, clock=clock)
    assert pacer.admit(90)
    clock.advance(59.9)
    assert not pacer.admit(20)
    clock.advance(0.2)  # the reservation just aged out of the window
    assert pacer.used() == 0
    assert pacer.admit(20)


def test_pacer_empty_window_admits_oversized_turn_to_avoid_deadlock():
    pacer = TpmPacer(budget_tokens=10, clock=FakeClock())
    assert pacer.admit(500)  # liveness guard: one oversized turn per window
    assert not pacer.admit(500)


def test_pacer_rejects_bad_configuration():
    with pytest.raises(ValueError):
        TpmPacer(budget_tokens=0)
    with pytest.raises(ValueError):
        TpmPacer(window_seconds=0)


def test_pacer_settle_reprices_a_reservation_after_the_call():
    pacer = TpmPacer(budget_tokens=100, clock=FakeClock())
    first = pacer.admit(60)
    pacer.settle(first, 20)  # the turn cost far less than estimated (#259)
    assert pacer.used() == 20
    assert pacer.admit(80) is not None  # would have failed against the stale 60


def test_pacer_settle_ignores_invalid_and_stale_admissions():
    clock = FakeClock()
    pacer = TpmPacer(budget_tokens=100, window_seconds=60, clock=clock)
    stale = pacer.admit(90)
    clock.advance(61)  # the entry ages out of the window
    pacer.settle(stale, 5)  # detached entry: harmless no-op
    assert pacer.used() == 0
    pacer.settle(None, 10)
    current = pacer.admit(30)
    pacer.settle(current, -4)  # negative measurement ignored
    pacer.settle(current, True)  # bools are not measurements
    assert pacer.used() == 30
    pacer.settle(current, 50)
    assert pacer.used() == 50


# --- FailureBreaker ---------------------------------------------------------


def test_breaker_opens_at_threshold_then_doubles_up_to_cap():
    clock = FakeClock()
    breaker = FailureBreaker(threshold=2, base_seconds=10, max_seconds=45, clock=clock)
    assert breaker.note_failure() is None  # below threshold
    assert breaker.cooldown_remaining() == 0
    assert breaker.note_failure() == 10  # opens with the base cooldown
    assert breaker.cooldown_remaining() == 10
    clock.advance(10)
    assert breaker.note_failure() == 20
    clock.advance(20)
    assert breaker.note_failure() == 40
    clock.advance(40)
    assert breaker.note_failure() == 45  # capped


def test_breaker_success_resets_streak():
    breaker = FailureBreaker(threshold=2, clock=FakeClock())
    breaker.note_failure()
    breaker.note_success()
    assert breaker.consecutive == 0
    assert breaker.cooldown_remaining() == 0
    assert breaker.note_failure() is None  # streak restarted


def test_breaker_excludes_local_context_errors_from_its_streak():
    assert "context_budget_exceeded" not in FailureBreaker.FAILURE_OUTCOMES
    for outcome in ("provider_error", "provider_timeout", "generation_deadline"):
        assert outcome in FailureBreaker.FAILURE_OUTCOMES


def test_breaker_rejects_bad_configuration():
    with pytest.raises(ValueError):
        FailureBreaker(threshold=0)
    with pytest.raises(ValueError):
        FailureBreaker(base_seconds=30, max_seconds=10)


# --- measured usage + environment wiring -------------------------------------


@pytest.mark.parametrize("provider,expected", [
    (object(), None),
    (SimpleNamespace(last_usage={}), None),
    (SimpleNamespace(last_usage={"prompt_token_count": 0}), None),
    (SimpleNamespace(last_usage={"prompt_token_count": "x"}), None),
    (SimpleNamespace(last_usage={"cached_content_token_count": 9}), None),
    (SimpleNamespace(last_usage={"prompt_token_count": 42}), 42),
    # #259: cached content is not billed against TPM at full weight, so
    # reservations go in net of it.
    (
        SimpleNamespace(
            last_usage={"prompt_token_count": 56858, "cached_content_token_count": 14336}
        ),
        42522,
    ),
    # An unusable cached count falls back to the full prompt.
    (SimpleNamespace(last_usage={"prompt_token_count": 50, "cached_content_token_count": -5}), 50),
    (
        SimpleNamespace(last_usage={"prompt_token_count": 50, "cached_content_token_count": "x"}),
        50,
    ),
    # Fully cached content still reserves one token-worth of accounting floor.
    (SimpleNamespace(last_usage={"prompt_token_count": 50, "cached_content_token_count": 50}), 0),
])
def test_estimated_turn_tokens(provider, expected):
    assert estimated_turn_tokens(provider) == expected


def test_pacing_defaults_from_environment():
    pacer, breaker, mode, ratio = pacing_from_environment()
    assert pacer.budget_tokens == DEFAULT_TPM_BUDGET
    assert pacer.window_seconds == DEFAULT_TPM_WINDOW_SECONDS
    assert breaker.threshold == DEFAULT_BREAKER_THRESHOLD
    assert breaker.base_seconds == DEFAULT_BREAKER_BASE_SECONDS
    assert breaker.max_seconds == DEFAULT_BREAKER_MAX_SECONDS
    # Marginal reservation is the default (#259); net keeps legacy semantics.
    assert mode == DEFAULT_TPM_RESERVE_MODE == "marginal"
    # Meter-calibrated billing ratio, tuned against a live storm round (#266).
    assert ratio == DEFAULT_TPM_BILLING_RATIO == 0.4


def test_reserve_mode_is_case_insensitive_and_validated(monkeypatch):
    monkeypatch.setenv("LLM_TPM_RESERVE_MODE", " NET ")
    assert pacing_from_environment()[2] == "net"
    monkeypatch.setenv("LLM_TPM_RESERVE_MODE", "cumulative")
    with pytest.raises(ProviderConfigurationError):
        pacing_from_environment()


def test_billing_ratio_is_validated_at_startup(monkeypatch):
    monkeypatch.setenv("LLM_TPM_BILLING_RATIO", " 0.25 ")
    assert pacing_from_environment()[3] == 0.25
    for value in ("", "lots", "0", "-0.5", "1.5", "nan", "inf"):
        monkeypatch.setenv("LLM_TPM_BILLING_RATIO", value)
        with pytest.raises(ProviderConfigurationError):
            pacing_from_environment()
    monkeypatch.setenv("LLM_TPM_BILLING_RATIO", "1.0")
    assert pacing_from_environment()[3] == 1.0


def test_zero_budget_disables_pacer_and_zero_threshold_disables_breaker(monkeypatch):
    monkeypatch.setenv("LLM_TPM_BUDGET", "0")
    pacer, breaker, _mode, _ratio = pacing_from_environment()
    assert pacer is None and breaker is not None
    monkeypatch.delenv("LLM_TPM_BUDGET")
    monkeypatch.setenv("LLM_BREAKER_THRESHOLD", "0")
    pacer, breaker, _mode, _ratio = pacing_from_environment()
    assert pacer is not None and breaker is None


@pytest.mark.parametrize("name", ["LLM_TPM_BUDGET", "LLM_BREAKER_THRESHOLD"])
def test_invalid_pacing_config_fails_loudly_at_startup(monkeypatch, name):
    monkeypatch.setenv(name, "lots")
    with pytest.raises(ProviderConfigurationError):
        pacing_from_environment()


def test_negative_pacing_budget_rejected(monkeypatch):
    monkeypatch.setenv("LLM_TPM_BUDGET", "-1")
    with pytest.raises(ProviderConfigurationError):
        pacing_from_environment()


# --- service integration ------------------------------------------------------


def paced_run(ticks, provider, pacer=None, breaker=None, **service_options):
    service = AgentService(provider, pacer=pacer, breaker=breaker, **service_options)
    sessions = SessionStore()

    async def scenario():
        return [await service.process_tick(item, sessions) for item in ticks]

    responses = asyncio.run(scenario())
    return provider, sessions, responses


def test_pacer_declines_second_oversized_turn_before_it_reaches_the_provider():
    provider, sessions, responses = paced_run(
        [tick(1), tick(2)],
        Provider(prompt_tokens=60),
        pacer=TpmPacer(budget_tokens=100, clock=FakeClock()),
        tpm_reserve_mode="net",
    )
    first, second = responses
    assert first.error is None and first.actions[0].model_dump() == RADIO
    assert provider.calls == 1
    assert second.error is not None and second.error.kind == "paced_skip"
    assert not second.actions
    assert provider.calls == 1  # the declined turn never called generate
    assert sessions.get("pacing-test").tick_diff.retry_required


def test_pacer_capacity_returns_with_the_window(capsys):
    clock = FakeClock()
    pacer = TpmPacer(budget_tokens=100, clock=clock)
    provider = Provider(prompt_tokens=60)
    service = AgentService(provider, pacer=pacer, tpm_reserve_mode="net")
    sessions = SessionStore()

    async def scenario():
        admitted = await service.process_tick(tick(1), sessions)  # reserves 60
        blocked = await service.process_tick(tick(2), sessions)  # 60+60 > 100
        clock.advance(60)  # the window rolls; capacity returns
        probe = await service.process_tick(tick(3), sessions)
        return admitted, blocked, probe

    admitted, blocked, probe = asyncio.run(scenario())
    assert admitted.error is None and blocked.error.kind == "paced_skip"
    output = capsys.readouterr().out
    assert 'result="tpm_budget"' in output and 'budget_tokens=100' in output
    assert probe.error is None and provider.calls == 2


def test_unmeasured_turns_pass_through_without_reserving():
    provider, _, responses = paced_run(
        [tick(1), tick(2)], Provider(), pacer=TpmPacer(budget_tokens=1, clock=FakeClock())
    )
    assert [response.error for response in responses] == [None, None]
    assert provider.calls == 2


class SettlingProvider(Provider):
    """Reports cached-content usage after each call, like a live session (#259)."""

    def __init__(self):
        super().__init__(prompt_tokens=60)
        self.usage_by_call = [
            {"prompt_token_count": 80, "cached_content_token_count": 60},  # net 20
            {"prompt_token_count": 95, "cached_content_token_count": 76},  # net 19
        ]

    async def generate(self, messages):
        if self.calls < len(self.usage_by_call):
            self.last_usage = self.usage_by_call[self.calls]
        return await super().generate(messages)


def test_admissions_settle_to_measured_cost_so_growth_does_not_overbook():
    pacer = TpmPacer(budget_tokens=100, clock=FakeClock())
    provider = SettlingProvider()  # estimated 60; measures net 20, then net 19
    service = AgentService(provider, pacer=pacer, tpm_reserve_mode="net")
    sessions = SessionStore()

    async def scenario():
        first = await service.process_tick(tick(1), sessions)  # reserves 60, settles to 20
        # Against a stale raw window (60 + 80 > 100) the second turn would be
        # declined; net reservations and settlement admit it.
        return first, await service.process_tick(tick(2), sessions)

    first, second = asyncio.run(scenario())
    assert first.error is None and second.error is None
    assert provider.calls == 2
    assert pacer.used() == 39  # settled costs: 20 + 19


class GrowingProvider(Provider):
    """Usage that grows by ``step`` tokens per call, like a live round (#259)."""

    def __init__(self, start=1000, step=500):
        super().__init__(prompt_tokens=start)
        self.step = step

    async def generate(self, messages):
        self.last_usage["prompt_token_count"] = max(
            0, self.last_usage["prompt_token_count"] + self.step
        )
        return await super().generate(messages)


def test_marginal_mode_reserves_ratio_discounted_net(capsys):
    # Issue #266: each turn reserves its measured net scaled by the billing
    # ratio -- neither raw cumulative (net mode) nor a growth prediction
    # (#261's mechanism, superseded when cache churn wedged it). The ratio is
    # pinned so the arithmetic does not track the tuned default.
    pacer = TpmPacer(budget_tokens=1400, clock=FakeClock())
    provider = GrowingProvider(start=1000, step=500)
    service = AgentService(provider, pacer=pacer,
                           tpm_billing_ratio=0.5)  # marginal is the default
    sessions = SessionStore()

    async def scenario():
        return [await service.process_tick(item, sessions)
                for item in (tick(1), tick(2), tick(3))]

    first, second, third = asyncio.run(scenario())
    # t1 reserves int(1000 * 0.5) = 500 and settles to int(1500 * 0.5) = 750;
    # t2's 750 does not fit beside the settled 750 (1500 > 1400) and is declined.
    assert first.error is None
    assert second.error is not None and second.error.kind == "paced_skip"
    assert third.error is not None and third.error.kind == "paced_skip"
    assert provider.calls == 1
    assert pacer.used() == 750
    output = capsys.readouterr().out
    assert 'result="tpm_budget"' in output and "estimated_tokens=750" in output


def test_marginal_mode_settles_downward_on_a_shrinking_context():
    # Issue #266: settlement follows the measured post-call cost in both
    # directions -- an evicted context frees window capacity instead of
    # ratcheting a stale (grown) estimate.
    pacer = TpmPacer(budget_tokens=5000, clock=FakeClock())
    provider = GrowingProvider(start=2000, step=-400)  # eviction-style shrink
    service = AgentService(provider, pacer=pacer,
                           tpm_billing_ratio=0.5)  # ratio pinned for the arithmetic
    sessions = SessionStore()

    async def scenario():
        return (
            await service.process_tick(tick(1), sessions),
            await service.process_tick(tick(2), sessions),
        )

    first, second = asyncio.run(scenario())
    assert first.error is None and second.error is None
    # t1 reserves 1000 -> settles int(1600 * 0.5) = 800; t2 reserves 800 ->
    # settles int(1200 * 0.5) = 600.
    assert pacer.used() == 1400


def test_net_mode_still_declines_after_two_full_context_turns():
    pacer = TpmPacer(budget_tokens=2500, clock=FakeClock())
    provider = GrowingProvider(start=1000, step=500)
    service = AgentService(provider, pacer=pacer, tpm_reserve_mode="net")
    sessions = SessionStore()

    async def scenario():
        responses = [
            await service.process_tick(tick(number), sessions) for number in range(1, 5)
        ]
        return responses

    responses = asyncio.run(scenario())
    # t1 reserves the full 1000 and settles to its post-call 1500; t2's
    # estimate of 1500 no longer fits beside the settled 1500 at all.
    assert responses[0].error is None
    assert all(r.error.kind == "paced_skip" for r in responses[1:])
    assert provider.calls == 1


def test_breaker_paces_until_cooldown_expires_then_allows_one_probe(capsys):
    clock = FakeClock()
    breaker = FailureBreaker(threshold=2, base_seconds=10, max_seconds=120, clock=clock)
    provider = Provider(failures=99)  # every call fails
    service = AgentService(provider, breaker=breaker)
    sessions = SessionStore()

    async def scenario():
        outcomes = []
        for number in (1, 2, 3):
            response = await service.process_tick(tick(number), sessions)
            outcomes.append(response.error.kind if response.error else None)
        calls_at_cooldown = provider.calls
        clock.advance(10.01)  # cooldown expires; next tick probes the provider again
        response = await service.process_tick(tick(4), sessions)
        outcomes.append(response.error.kind if response.error else None)
        return outcomes, calls_at_cooldown

    outcomes, calls_at_cooldown = asyncio.run(scenario())
    assert outcomes == ["provider_error", "provider_error", "paced_skip", "provider_error"]
    assert calls_at_cooldown == 2  # tick 3 was declined before generate
    output = capsys.readouterr().out
    assert "quota.breaker" in output and "backoff_seconds=10.0" in output
    assert 'result="breaker_cooldown"' in output
