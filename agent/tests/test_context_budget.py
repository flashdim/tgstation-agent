import asyncio
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.protocol import TickRequest
from app.provider import (
    ContextBudgetError,
    GeminiLiveProvider,
    OpenAICompatibleProvider,
    ProviderConfigurationError,
    ProviderError,
    RequestBudget,
    _function_tools,
    _live_function_declarations,
)
from app.service import AgentService, SessionStore


def tick(number=1, round_id="a", law="Protect crew"):
    return TickRequest.model_validate({
        "version": 1,
        "tick_id": number,
        "round_id": round_id,
        "laws": [{"kind": "inherent", "text": law}],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 1},
        "events": [],
    })


def openai_provider():
    provider = OpenAICompatibleProvider(base_url="http://localhost/v1", model="primary")
    provider.captured = []

    async def complete(**kwargs):
        provider.captured.append(deepcopy(kwargs))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[]))])

    provider.client.chat.completions.create = AsyncMock(side_effect=complete)
    return provider


@pytest.fixture(autouse=True)
def _keep_proactive_compaction_off(monkeypatch):
    """Pin legacy behavior: these tests assert on raw multi-turn history.

    Proactive compaction (LLM_COMPACT_KEEP_TURNS, default on since #217) folds older pairs into
    the bounded summary instead of retaining them raw. Its own coverage lives in
    tests/test_round_compaction.py; this file targets mechanisms that need full raw context.
    """
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", "0")




@pytest.mark.parametrize("kind", ["live", "openai"])
def test_provider_budget_counts_unicode_tools_and_output(monkeypatch, kind):
    provider = (
        GeminiLiveProvider(api_key="test-key")
        if kind == "live" else openai_provider()
    )
    messages = [{"role": "system", "content": "laws"},
                {"role": "user", "content": "😀" * 100}]
    assert provider.request_fits(messages)
    provider.budget = RequestBudget(2000, 1000)
    assert not provider.request_fits(messages)
    with pytest.raises(ContextBudgetError):
        asyncio.run(provider.generate(messages))

    provider.budget = RequestBudget(32768, 1024)
    assert provider.request_fits(messages)
    tool_function = "_live_function_declarations" if kind == "live" else "_function_tools"
    monkeypatch.setattr(f"app.provider.{tool_function}", lambda: [{"description": "x" * 40000}])
    assert not provider.request_fits(messages)


@pytest.mark.parametrize(
    "messages",
    [[], [{"role": "system", "content": "laws"}, {"role": "user"}]],
)
def test_live_malformed_conversations_raise_provider_error(messages):
    provider = GeminiLiveProvider(api_key="test-key")
    with pytest.raises(ProviderError):
        asyncio.run(provider.generate(messages))


def test_eviction_preserves_latest_complete_turns_and_laws(capsys, monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    async def exercise():
        provider = openai_provider()
        service = AgentService(provider, personality_seed=b"seed")
        sessions = SessionStore()
        await service.process_tick(tick(), sessions)
        session = sessions.get("a")
        old = [
            {"role": "user", "content": "old-" + "😀" * 400},
            {"role": "assistant", "content": "old-reply"},
            {"role": "user", "content": "new-" + "é" * 300},
            {"role": "assistant", "content": "new-reply"},
        ]
        session.messages = deepcopy(old)
        payload = tick(2, law="NEW authoritative law")
        system = {"role": "system", "content": service._system_message(payload, session.personality)}
        user = {"role": "user", "content": service._user_message(payload, [])}
        candidate = [system, *old[2:], user]
        # Recalibrated for agent#45 (holopad actions + tool descriptions grew schema by ~1.7k):
        # with the same "x" * 2000 input the openai full-request estimate now measures ~29k,
        # so the binary search range must extend past 32768 to find a fit.
        low, high = 1025, 40960
        while low < high:
            provider.budget.context_tokens = (low + high) // 2
            if provider.request_fits(candidate):
                high = provider.budget.context_tokens
            else:
                low = provider.budget.context_tokens + 1
        # Headroom above the binary-searched minimum: exactly enough for one retained
        # old turn but not all of them. Prompt edits shift this window by their byte delta,
        # so keep a modest buffer rather than tuning to the precise boundary (#276).
        provider.budget.context_tokens = high + 1024
        assert not provider.request_fits([system, *old, user])
        await service.process_tick(payload, sessions)
        sent = provider.captured[-1]
        assert provider.request_fits(sent["messages"])
        assert sent["max_tokens"] == provider.budget.output_tokens
        assert "NEW authoritative law" in sent["messages"][0]["content"]
        assert sent["messages"][1:3] == old[2:]
        assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "user"]
        assert session.messages[:2] == old[2:]

    asyncio.run(exercise())
    assert "context.eviction evicted_turns=1" in capsys.readouterr().out


def test_oversize_fails_closed_without_history_or_law_truncation(capsys):
    async def exercise():
        provider = openai_provider()
        service = AgentService(provider, personality_seed=b"seed")
        sessions = SessionStore()
        await service.process_tick(tick(), sessions)
        previous = deepcopy(sessions.get("a").messages)
        provider.budget = RequestBudget(1500, 1000)
        result = await service.process_tick(tick(2, law="🛡" * 500), sessions)
        assert result.actions == []
        assert result.error is not None and result.error.kind == "context_budget_exceeded"
        assert provider.client.chat.completions.create.await_count == 1
        assert sessions.get("a").messages == previous
        # Was 32768 pre-#46: the core-display / status-display / announce-channel /
        # floor-bolts schema grew the serialized tools by ~2.4k estimated tokens
        # (measured minimum pass just above 33000). Keep derived windows in this file
        # in sync with the recalibration comments below.
        # Recalibrated for agent#45 (holopad actions + tool descriptions, +1.7k tokens):
        # measured minimum now passes just above ~35000; bump to 38912 (36864 + 2048).
        provider.budget = RequestBudget(38912, 1024)
        await service.process_tick(tick(2, law="🛡" * 500), sessions)
        sent = provider.captured[-1]["messages"]
        assert "🛡" * 500 in sent[0]["content"]
        assert provider.request_fits(sent)

    asyncio.run(exercise())
    assert "context_budget_exceeded" in capsys.readouterr().out


def test_budgeted_concurrency_and_reset_isolate_rounds():
    async def exercise():
        provider = openai_provider()
        service = AgentService(provider, personality_seed=b"seed")
        sessions = SessionStore()
        await asyncio.gather(
            service.process_tick(tick(1, "a", "LAW_A"), sessions),
            service.process_tick(tick(1, "b", "LAW_B"), sessions),
        )
        await sessions.reset("a")
        await service.process_tick(tick(1, "a", "LAW_A_NEW"), sessions)
        sent = provider.captured[-1]["messages"]
        assert len(sent) == 2
        assert "LAW_A_NEW" in sent[0]["content"] and "LAW_B" not in str(sent)
        assert len(sessions.get("b").messages) == 2
        await sessions.reset(None)
        assert sessions.get("b").messages == []

    asyncio.run(exercise())


def test_budget_configuration_validates_and_applies_to_fallback(monkeypatch):
    # The serialized tool definitions are part of the request estimate as well.
    # Recalibrated for agent#206: the record-write actions grew the serialized
    # openai tool schema to ~30.8k bytes of estimated request with a 10k-char user
    # message, so 30000 no longer fits a representative mid-size request.
    # Recalibrated for agent#45 (holopad actions + tool descriptions, +1.7k tokens):
    # measured minimum now passes just above ~36500; bump to 42000 (40000 + 2000).
    monkeypatch.setenv("LLM_CONTEXT_TOKENS", "42000")
    monkeypatch.setenv("LLM_OUTPUT_TOKENS", "2000")
    monkeypatch.setenv("LLM_MODEL", "primary")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "fallback")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost/v1")
    provider = OpenAICompatibleProvider.from_environment()
    assert (provider.budget.context_tokens, provider.budget.output_tokens) == (42000, 2000)
    messages = [{"role": "system", "content": "laws"}, {"role": "user", "content": "x" * 10000}]
    assert provider.request_fits(messages)
    provider.budget.context_tokens = 5000
    assert not provider.request_fits(messages)
    # 42000 >= context (42000), so the configuration check must still reject it.
    monkeypatch.setenv("LLM_OUTPUT_TOKENS", "42000")
    with pytest.raises(ProviderConfigurationError):
        OpenAICompatibleProvider.from_environment()


def test_output_limit_is_a_retryable_provider_failure():
    async def exercise():
        provider = openai_provider()
        provider.client.chat.completions.create = AsyncMock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(tool_calls=[]))]
        ))
        with pytest.raises(ProviderError, match="output budget"):
            await provider.generate([
                {"role": "system", "content": "laws"},
                {"role": "user", "content": "observation"},
            ])
        service = AgentService(provider, personality_seed=b"seed")
        sessions = SessionStore()
        await service.process_tick(tick(), sessions)
        assert sessions.get("a").messages == []
        await service.process_tick(tick(), sessions)
        assert provider.client.chat.completions.create.await_count == 3

    asyncio.run(exercise())


# Calibration window of test_safe_rotation_does_not_claim_provider_compression_savings
# in tests/test_live_sessions.py: the provider fits one request when
# estimate + trigger + output <= context, so the serialized tool definitions -- the part
# that grows with every new action -- must stay under context - trigger - output.
# agent#206 checklist step 6 asks for a RequestBudget recalibration once the schema
# outgrows that window; this guard turns such drift into a failure here, with the
# recalibration instructions, instead of a confusing rotation-test failure later.
# Recalibrated for agent#206: with the record-write actions the live full-request
# estimate is ~24.4k bytes, moving the safe-rotation window to roughly [30380,
# 33662); 32000 sits inside it with headroom for both providers' schema growth.
# Recalibrated for agent#45 (four holopad actions + tool descriptions, +1737 bytes
# of serialized schema): the openai tool schema estimates at 28852 tokens, so the
# ceiling needs context >= 34876; 35000 sits inside the same window with headroom
# for both providers' schema growth.
# Recalibrated for the call_holopad -> speak_via_holopad swap (tgstation#212 follow-up,
# +329 tokens of serialized schema): the openai tool schema estimates at 29181 tokens, so
# the ceiling needs context >= 35205; 35500 restores modest headroom while keeping this
# deliberately tight synthetic guard.
CALIBRATED_CONTEXT_TOKENS = 35500
CALIBRATED_TRIGGER_TOKENS = 5000
CALIBRATED_OUTPUT_TOKENS = 1024


def _iter_schema_keys(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _iter_schema_keys(value)
    elif isinstance(node, list):
        for item in node:
            yield from _iter_schema_keys(item)


@pytest.mark.parametrize("kind", ["openai", "live"])
def test_tool_schemas_omit_pydantic_title_metadata(kind):
    # Auto-generated titles are pure wire overhead (~2 KB/request on the OpenAI path;
    # live declarations already whitelist them out) that constrained decoding never reads.
    if kind == "openai":
        parameters_list = [tool["function"]["parameters"] for tool in _function_tools()]
    else:
        parameters_list = [decl["parameters"] for decl in _live_function_declarations()]
    assert parameters_list
    for parameters in parameters_list:
        assert "title" not in set(_iter_schema_keys(parameters))


@pytest.mark.parametrize("kind", ["live", "openai"])
def test_tool_schema_footprint_stays_within_calibrated_window(kind):
    declarations = _live_function_declarations() if kind == "live" else _function_tools()
    budget = RequestBudget(CALIBRATED_CONTEXT_TOKENS, CALIBRATED_OUTPUT_TOKENS)
    estimate = budget.estimate({"tools": declarations}, 0)
    ceiling = CALIBRATED_CONTEXT_TOKENS - CALIBRATED_TRIGGER_TOKENS - CALIBRATED_OUTPUT_TOKENS
    assert estimate <= ceiling, (
        f"the {kind} tool schema estimates at {estimate} tokens, past the calibrated "
        f"window ceiling of {ceiling} ({CALIBRATED_CONTEXT_TOKENS} context minus "
        f"{CALIBRATED_TRIGGER_TOKENS} trigger minus {CALIBRATED_OUTPUT_TOKENS} output); "
        "recalibrate the RequestBudget in tests/test_live_sessions.py per agent#206 "
        "checklist step 6"
    )
