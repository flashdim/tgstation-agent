import asyncio
import json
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


def test_eviction_preserves_latest_complete_turns_and_laws(capsys):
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
        low, high = 1025, 32768
        while low < high:
            provider.budget.context_tokens = (low + high) // 2
            if provider.request_fits(candidate):
                high = provider.budget.context_tokens
            else:
                low = provider.budget.context_tokens + 1
        provider.budget.context_tokens = high + 512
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


def test_oversize_fails_closed_without_history_or_law_truncation(caplog, capsys, monkeypatch):
    monkeypatch.setenv("LLM_DIAGNOSTICS", "on")

    async def exercise():
        provider = openai_provider()
        service = AgentService(provider, personality_seed=b"seed")
        sessions = SessionStore()
        await service.process_tick(tick(), sessions)
        previous = deepcopy(sessions.get("a").messages)
        provider.budget = RequestBudget(1500, 1000)
        result = await service.process_tick(tick(2, law="🛡" * 500), sessions)
        assert result.actions == []
        assert provider.client.chat.completions.create.await_count == 1
        assert sessions.get("a").messages == previous
        provider.budget = RequestBudget(32768, 1024)
        await service.process_tick(tick(2, law="🛡" * 500), sessions)
        sent = provider.captured[-1]["messages"]
        assert json.dumps("🛡" * 500)[1:-1] in sent[0]["content"]
        assert provider.request_fits(sent)

    asyncio.run(exercise())
    assert "exceeds the configured context budget" in caplog.text
    assert "estimated_total=" in caplog.text and "context_limit=1500" in caplog.text
    records = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("{")
    ]
    failed_request = next(record for record in records if record["event"] == "provider.request.error")
    assert failed_request["result"] == "context_budget_exceeded"
    assert failed_request["estimated_total"] > failed_request["context_limit"] == 1500
    assert failed_request["output_reserve"] == 1000
    assert failed_request["request"]["max_tokens"] == 1000
    assert json.dumps("🛡" * 500)[1:-1] in failed_request["request"]["messages"][0]["content"]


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
    monkeypatch.setenv("LLM_CONTEXT_TOKENS", "20000")
    monkeypatch.setenv("LLM_OUTPUT_TOKENS", "2000")
    monkeypatch.setenv("LLM_MODEL", "primary")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "fallback")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost/v1")
    provider = OpenAICompatibleProvider.from_environment()
    assert (provider.budget.context_tokens, provider.budget.output_tokens) == (20000, 2000)
    messages = [{"role": "system", "content": "laws"}, {"role": "user", "content": "x" * 10000}]
    assert provider.request_fits(messages)
    provider.budget.context_tokens = 5000
    assert not provider.request_fits(messages)
    monkeypatch.setenv("LLM_OUTPUT_TOKENS", "20000")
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
