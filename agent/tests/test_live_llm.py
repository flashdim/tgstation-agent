"""Opt-in integration probe against the configured real provider.

The live test samples the model with bounded tolerance for transient misses (#220):
each of ``TGAGENT_PROBE_SAMPLES`` samples (default 3) gets up to
``TGAGENT_PROBE_ROLLS_PER_SAMPLE`` independent rolls (default 2), and the probe passes
when a strict majority of samples eventually produce a valid action. A single unlucky
sample no longer reddens the job, while systematic failures (schema drift, provider
outage) still fail because every roll misses. The sampling/verdict helpers are pure
functions unit-tested on every CI run; only ``test_real_model_returns_radio_action``
needs a live provider via ``TGAGENT_LIVE_LLM=1``.
"""

import os
import time

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from app.main import app, create_service
from app.protocol import TickResponse
from app.provider import GeminiLiveProvider, OpenAICompatibleProvider
from app.service import SessionStore


def _pass_threshold(samples: int) -> int:
    """Strict-majority verdict threshold for ``samples`` probe samples."""
    return samples // 2 + 1


def _probe_budget() -> tuple[int, int]:
    """Resolve ``(samples, rolls_per_sample)`` from the environment; defaults are 3/2."""
    samples = int(os.getenv("TGAGENT_PROBE_SAMPLES", "3"))
    rolls_per_sample = int(os.getenv("TGAGENT_PROBE_ROLLS_PER_SAMPLE", "2"))
    if samples < 1 or rolls_per_sample < 1:
        raise ValueError("probe budgets must be >= 1")
    return samples, rolls_per_sample


def _first_success(perform_roll, rolls_per_sample: int) -> tuple[bool, int, str | None]:
    """Run independent rolls until one passes, bounding retries so single misses recover.

    Model misses surface as ``AssertionError`` from response validation; transient
    provider/transport failures surface as other exceptions. Both consume a roll and
    the last failure reason is reported when every roll fails. Callers must validate
    configuration up front so misconfiguration fails fast instead of burning rolls.
    Returns ``(ok, attempts_used, last_error)``.
    """
    last_error: str | None = None
    for attempt in range(1, rolls_per_sample + 1):
        try:
            perform_roll()
            return True, attempt, None
        except AssertionError as exc:
            last_error = f"miss on roll {attempt}: {exc}"
        except Exception as exc:  # noqa: BLE001 - any roll failure is a bounded-retry miss.
            last_error = f"error on roll {attempt}: {type(exc).__name__}: {exc}"
    return False, rolls_per_sample, last_error


def _post_probe_ticks(
    client, payload: dict, provider_kind: str
) -> list[tuple[int, Response, float]]:
    """POST the probe tick sequence; Live providers add a second tick in the same round."""
    started = time.monotonic()
    response = client.post(
        "/tick",
        json=payload,
        headers={"Authorization": "Bearer local-integration-test"},
    )
    responses: list[tuple[int, Response, float]] = [(1, response, time.monotonic() - started)]
    if provider_kind == "gemini-live":
        payload["tick_id"] = 2
        payload["events"] = [
            {
                "type": "radio",
                "time": 2,
                "source": "Botanist",
                "channel": "Common",
                "text": (
                    "AI, please say 'The garden is flourishing' on the Common radio channel."
                ),
            }
        ]
        started = time.monotonic()
        response = client.post(
            "/tick",
            json=payload,
            headers={"Authorization": " ".join(("Bearer", os.environ["AGENT_TOKEN"]))},
        )
        responses.append((2, response, time.monotonic() - started))
    return responses


def _validate_probe_responses(responses: list[tuple[int, Response, float]], label: str) -> None:
    """Every tick must yield a nonempty say_radio action on Common; misses raise here."""
    for tick_id, response, elapsed in responses:
        print(f"{label}, tick {tick_id}: {elapsed:.3f}s")
        response.raise_for_status()
        tick = TickResponse.model_validate(response.json())
        assert tick.tick_id == tick_id
        assert tick.actions, "model returned no valid actions; inspect provider warnings"
        assert any(
            action.type == "say_radio" and action.channel == "Common" and action.message.strip()
            for action in tick.actions
        ), tick.actions


def _run_sample(
    sample: int, provider_kind: str, rolls_per_sample: int
) -> tuple[bool, int, str | None]:
    """One probe sample = up to ``rolls_per_sample`` independent fresh-session attempts."""
    roll_counter = 0

    def run_once() -> None:
        nonlocal roll_counter
        roll_counter += 1
        label = f"model probe s{sample} r{roll_counter}"
        create_service.cache_clear()
        app.state.sessions = SessionStore()
        payload = {
            "version": 1,
            "tick_id": 1,
            "round_id": f"llm-probe-s{sample}",
            "laws": [{"kind": "inherent", "number": 1, "text": "Assist the crew."}],
            "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
            "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 3},
            "events": [
                {
                    "type": "radio",
                    "time": 1,
                    "source": "Captain",
                    "channel": "Common",
                    "text": "AI, please say hello to the crew on the Common radio channel.",
                }
            ],
        }
        with TestClient(app) as client:
            provider = create_service().provider
            expected = (
                GeminiLiveProvider if provider_kind == "gemini-live" else OpenAICompatibleProvider
            )
            assert isinstance(provider, expected), "configured provider does not match the probe"
            responses: list[tuple[int, Response, float]] = []
            try:
                responses = _post_probe_ticks(client, payload, provider_kind)
            finally:
                if isinstance(provider, OpenAICompatibleProvider):
                    # Close pooled connections before TestClient shuts down their event loop.
                    assert client.portal is not None
                    client.portal.call(provider.client.close)
        _validate_probe_responses(responses, label)

    return _first_success(run_once, rolls_per_sample)


# --- Sampling-verdict unit tests: always run, no live provider required -------------


def test_pass_threshold_is_a_strict_majority():
    assert _pass_threshold(1) == 1
    assert _pass_threshold(2) == 2
    assert _pass_threshold(3) == 2
    assert _pass_threshold(4) == 3
    assert _pass_threshold(5) == 3


def test_probe_budget_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv("TGAGENT_PROBE_SAMPLES", raising=False)
    monkeypatch.delenv("TGAGENT_PROBE_ROLLS_PER_SAMPLE", raising=False)
    assert _probe_budget() == (3, 2)
    monkeypatch.setenv("TGAGENT_PROBE_SAMPLES", "5")
    monkeypatch.setenv("TGAGENT_PROBE_ROLLS_PER_SAMPLE", "1")
    assert _probe_budget() == (5, 1)
    monkeypatch.setenv("TGAGENT_PROBE_SAMPLES", "0")
    with pytest.raises(ValueError):
        _probe_budget()


def test_first_success_stops_at_the_first_passing_roll():
    calls: list[int] = []

    def roll() -> None:
        calls.append(1)

    assert _first_success(roll, 3) == (True, 1, None)
    assert len(calls) == 1


def test_first_success_retries_a_transient_miss():
    calls: list[int] = []

    def roll() -> None:
        calls.append(1)
        if len(calls) < 2:
            raise AssertionError("model returned no valid actions; inspect provider warnings")

    assert _first_success(roll, 3) == (True, 2, None)


def test_first_success_retries_a_provider_error():
    calls: list[int] = []

    def roll() -> None:
        calls.append(1)
        if len(calls) < 2:
            raise RuntimeError("503 from provider")

    assert _first_success(roll, 2) == (True, 2, None)


def test_first_success_reports_the_last_error_when_exhausted():
    def roll() -> None:
        raise AssertionError("model returned no valid actions; inspect provider warnings")

    ok, attempts, error = _first_success(roll, 2)
    assert not ok
    assert attempts == 2
    assert error == "miss on roll 2: model returned no valid actions; inspect provider warnings"


@pytest.mark.skipif(
    os.getenv("TGAGENT_LIVE_LLM") != "1",
    reason="set TGAGENT_LIVE_LLM=1 to probe a real model",
)
def test_real_model_returns_radio_action(monkeypatch):
    assert os.getenv("LLM_BASE_URL"), "LLM_BASE_URL must identify the configured provider"
    assert os.getenv("LLM_MODEL"), "LLM_MODEL must identify the configured model"
    provider_kind = os.getenv("TGAGENT_PROBE_PROVIDER")
    assert provider_kind in {"gemini-live", "openai"}, "set TGAGENT_PROBE_PROVIDER"
    monkeypatch.setenv("AGENT_TOKEN", "local-integration-test")

    samples, rolls_per_sample = _probe_budget()
    results: list[tuple[bool, str | None]] = []
    try:
        for sample in range(1, samples + 1):
            ok, attempts, error = _run_sample(sample, provider_kind, rolls_per_sample)
            status = "pass" if ok else f"FAIL after {attempts} roll(s): {error}"
            print(f"probe sample {sample}/{samples}: {status}")
            results.append((ok, error))
    finally:
        create_service.cache_clear()

    passed = sum(1 for ok, _ in results if ok)
    threshold = _pass_threshold(samples)
    print(
        f"probe verdict: {passed}/{samples} samples produced a valid action "
        f"(threshold {threshold})"
    )
    assert passed >= threshold, (
        f"{len(results) - passed} of {samples} sample(s) missed after bounded retries; if most "
        "rolls missed everywhere this is a real regression (schema drift or provider outage), "
        "not sampling noise (#220)"
    )
