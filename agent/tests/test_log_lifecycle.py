import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import RateLimitError

from app import diagnostics
from app.main import app
from app.protocol import ActionResult, SayRadio, TickRequest
from app.provider import OpenAICompatibleProvider, ProviderError
from app.service import AgentService, SessionStore

TOKEN = "test-agent-token"
TICK = {
    "version": 1,
    "tick_id": 1,
    "round_id": "round-a",
    "laws": [],
    "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
    "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 3},
    "events": [
        {
            "type": "radio",
            "time": 1,
            "source": "Crew",
            "channel": "Command",
            "text": "private player text",
        },
        {
            "type": "speech",
            "time": 2,
            "source": "unsafe\nspeaker",
            "text": "another private message",
        },
    ],
    "action_results": [
        {
            "action_index": 0,
            "type": "say_radio",
            "ok": False,
            "response_tick_id": 7,
            "reason": "invalid_channel",
        }
    ],
}


@pytest.fixture
def summaries(monkeypatch):
    records = []
    monkeypatch.setattr(
        diagnostics,
        "summary",
        lambda event, *, level="INFO", **fields: records.append((event, level, fields)),
        raising=False,
    )
    monkeypatch.setenv("LLM_DIAGNOSTICS", "off")
    return records


def test_tick_logs_bounded_event_metadata_and_separate_results(monkeypatch, summaries):
    class FakeProvider:
        def __init__(self):
            self.calls = 0

        async def generate(self, messages):
            self.calls += 1
            return [
                SayRadio(
                    type="say_radio",
                    channel="Command",
                    message="private proposed response",
                )
            ]

    provider = FakeProvider()
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    monkeypatch.setattr("app.main.create_service", lambda: AgentService(provider))
    app.state.sessions = SessionStore()
    with TestClient(app) as client:
        response = client.post("/tick", json=TICK, headers={"Authorization": f"Bearer {TOKEN}"})
        replay_response = client.post(
            "/tick", json=TICK, headers={"Authorization": f"Bearer {TOKEN}"}
        )
        conflict_response = client.post(
            "/tick",
            json={**TICK, "station_name": "Different"},
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        reset_response = client.post(
            "/reset",
            json={"version": 1, "round_id": "round-a"},
            headers={"Authorization": f"Bearer {TOKEN}"},
        )

    assert response.status_code == 200
    assert replay_response.status_code == 200
    assert conflict_response.status_code == 409
    assert reset_response.status_code == 200
    assert provider.calls == 1
    records = [(event, fields) for event, _, fields in summaries]
    assert (
        "tick.event",
        {"source": "radio", "channel": "Command", "speaker": "Crew"},
    ) in records
    assert (
        "tick.event",
        {"source": "speech", "channel": None, "speaker": None},
    ) in records
    assert (
        "action.result",
        {
            "result": "failure",
            "response_tick_id": 7,
            "action_index": 0,
            "reason": "invalid_channel",
        },
    ) in records
    generation = next(fields for event, fields in records if event == "generation.result")
    assert generation["result"] == "proposed"
    assert generation["action_count"] == 1
    assert ("tick.response", {"result": "proposed", "action_count": 1}) in records
    assert ("tick.replay", {"result": "cached"}) in records
    assert ("tick.replay", {"result": "conflict"}) in records
    assert ("tick.response", {"result": "replay", "action_count": 1}) in records
    assert any(event == "tick.result" and fields["result"] == "conflict" for event, fields in records)
    assert ("reset.result", {"result": "success"}) in records
    assert "private player text" not in repr(records)
    assert "another private message" not in repr(records)
    assert "private proposed response" not in repr(records)


def test_generation_outcomes_distinguish_provider_timeout_and_deadline(summaries):
    class ProviderTimedOut:
        async def generate(self, messages):
            context = diagnostics.context.get()
            if context is not None:
                context["provider_outcome"] = "provider_timeout"
            raise ProviderError("raw provider error")

    class SlowProvider:
        async def generate(self, messages):
            await asyncio.sleep(0.03)
            return []

    class BrokenProvider:
        async def generate(self, messages):
            raise RuntimeError("sensitive unknown failure")

    async def exercise():
        payload = TickRequest.model_validate({**TICK, "events": [], "action_results": []})
        context_token = diagnostics.context.set({})
        try:
            await AgentService(ProviderTimedOut()).process_tick(payload, SessionStore())
        finally:
            diagnostics.context.reset(context_token)
        await AgentService(SlowProvider(), generation_deadline_seconds=0.001).process_tick(
            payload.model_copy(update={"tick_id": 2}), SessionStore()
        )
        with pytest.raises(RuntimeError, match="sensitive unknown failure"):
            await AgentService(BrokenProvider()).process_tick(
                payload.model_copy(update={"tick_id": 3}), SessionStore()
            )

    asyncio.run(exercise())

    results = [fields["result"] for event, _, fields in summaries if event == "generation.result"]
    assert results == ["provider_timeout", "generation_deadline", "unknown_error"]
    assert "raw provider error" not in repr(summaries)
    assert "sensitive unknown failure" not in repr(summaries)


def test_in_flight_replay_keeps_its_summary_state(summaries):
    class WaitingProvider:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def generate(self, messages):
            self.started.set()
            await self.release.wait()
            return []

    async def exercise():
        provider = WaitingProvider()
        service = AgentService(provider)
        sessions = SessionStore()
        payload = TickRequest.model_validate({**TICK, "events": [], "action_results": []})

        async def request():
            token = diagnostics.context.set({})
            try:
                await service.process_tick(payload, sessions)
                return (diagnostics.context.get() or {}).get("outcome")
            finally:
                diagnostics.context.reset(token)

        first = asyncio.create_task(request())
        await provider.started.wait()
        second = asyncio.create_task(request())
        await asyncio.sleep(0)
        provider.release.set()
        return await asyncio.gather(first, second)

    outcomes = asyncio.run(exercise())

    assert outcomes == ["success", "in_flight"]
    assert ("tick.replay", "INFO", {"result": "in_flight"}) in summaries


def test_repeat_guard_logs_suppression_without_message_content(summaries):
    class RepeatingProvider:
        async def generate(self, messages):
            return [SayRadio(type="say_radio", channel="Command", message="private radio message")]

    async def exercise():
        service = AgentService(RepeatingProvider())
        sessions = SessionStore()
        payload = TickRequest.model_validate({**TICK, "events": [], "action_results": []})
        first = await service.process_tick(payload, sessions)
        second_payload = payload.model_copy(
            update={
                "tick_id": 2,
                "action_results": [
                    ActionResult(
                        action_index=0,
                        type="say_radio",
                        ok=True,
                        response_tick_id=1,
                    )
                ],
            }
        )
        second = await service.process_tick(second_payload, sessions)
        return first, second

    first, second = asyncio.run(exercise())

    assert len(first.actions) == 1
    assert second.actions == []
    suppression = next(
        fields for event, _, fields in summaries if event == "communication.suppressed"
    )
    assert suppression == {"result": "duplicate", "channel": "Command"}
    assert "private radio message" not in repr(summaries)


def test_repeat_guard_summary_does_not_call_filtered_output_quiet(monkeypatch, capsys):
    class RepeatingProvider:
        async def generate(self, messages):
            return [SayRadio(type="say_radio", channel="Command", message="private radio message")]

    async def exercise():
        service = AgentService(RepeatingProvider())
        sessions = SessionStore()
        payload = TickRequest.model_validate({**TICK, "events": [], "action_results": []})
        await service.process_tick(payload, sessions)
        await service.process_tick(
            payload.model_copy(
                update={
                    "tick_id": 2,
                    "action_results": [
                        ActionResult(
                            action_index=0,
                            type="say_radio",
                            ok=True,
                            response_tick_id=1,
                        )
                    ],
                }
            ),
            sessions,
        )

    monkeypatch.setenv("LLM_DIAGNOSTICS", "summary")
    asyncio.run(exercise())

    output = capsys.readouterr().out
    assert 'generation.result result="suppressed"' in output
    assert 'generation.result result="quiet"' not in output
    assert "private radio message" not in output


def test_provider_failure_and_fallback_summaries_are_warn_level(monkeypatch, capsys):
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    rate_limit = RateLimitError(
        "sensitive upstream response", response=httpx.Response(429, request=request), body=None
    )
    provider = OpenAICompatibleProvider(
        base_url="http://localhost/v1",
        model="primary",
        fallback_model="backup",
    )
    provider.client.chat.completions.create = AsyncMock(side_effect=[rate_limit, rate_limit])
    monkeypatch.setenv("LLM_DIAGNOSTICS", "summary")

    with pytest.raises(ProviderError):
        asyncio.run(provider.generate([{"role": "user", "content": "private prompt"}]))

    output = capsys.readouterr().out
    assert 'WARN provider.result provider="openai_compatible"' in output
    assert 'WARN provider.fallback provider="openai_compatible"' in output
    assert "sensitive upstream response" not in output
    assert "private prompt" not in output


def test_whitespace_padded_off_mode_keeps_legacy_warnings(monkeypatch, caplog):
    class BrokenProvider:
        async def generate(self, messages):
            raise ProviderError("sensitive provider error")

    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    rate_limit = RateLimitError(
        "sensitive upstream response", response=httpx.Response(429, request=request), body=None
    )
    completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[]))])
    fallback_provider = OpenAICompatibleProvider(
        base_url="http://localhost/v1", model="primary", fallback_model="backup"
    )
    fallback_provider.client.chat.completions.create = AsyncMock(
        side_effect=[rate_limit, completion]
    )
    monkeypatch.setenv("LLM_DIAGNOSTICS", " OFF ")
    context_token = diagnostics.context.set({})
    try:
        with caplog.at_level(logging.WARNING):
            asyncio.run(
                AgentService(BrokenProvider()).process_tick(
                    TickRequest.model_validate({**TICK, "events": [], "action_results": []}),
                    SessionStore(),
                )
            )
            asyncio.run(fallback_provider.generate([{"role": "user", "content": "prompt"}]))
    finally:
        diagnostics.context.reset(context_token)

    assert "Provider error for round=round-a tick_id=1" in caplog.text
    assert "trying configured fallback once" in caplog.text


def test_verbose_mode_keeps_detailed_provider_and_generation_diagnostics(monkeypatch, capsys):
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    rate_limit = RateLimitError(
        "sensitive upstream response", response=httpx.Response(429, request=request), body=None
    )
    provider = OpenAICompatibleProvider(base_url="http://localhost/v1", model="primary")
    provider.client.chat.completions.create = AsyncMock(side_effect=rate_limit)
    monkeypatch.setenv("LLM_DIAGNOSTICS", "on")

    async def exercise():
        payload = TickRequest.model_validate({**TICK, "events": [], "action_results": []})
        return await AgentService(provider).process_tick(payload, SessionStore())

    response = asyncio.run(exercise())
    output = capsys.readouterr().out.splitlines()
    records = []
    for line in output:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)

    provider_response = next(record for record in records if record["event"] == "provider.response")
    failed_request = next(record for record in records if record["event"] == "provider.request.error")
    generation_result = next(
        record for record in records if record["event"] == "generation.result"
    )
    assert response.actions == []
    assert provider_response["outcome"] == "provider_error"
    assert provider_response["error_type"] == "RateLimitError"
    assert provider_response["status"] == 429
    assert generation_result["outcome"] == "provider_error"
    assert generation_result["actions"] == []
    assert failed_request["result"] == "provider_error"
    assert failed_request["request"]["messages"] == (
        provider.client.chat.completions.create.call_args.kwargs["messages"]
    )
    assert any(
        line.startswith("20") and " WARN generation.result " in line
        and 'result="provider_error"' in line
        for line in output
    )
    assert "sensitive upstream response" not in "\n".join(output)


@pytest.mark.parametrize(
    ("provider_outcome", "expected_summary"),
    [("quiet", "quiet"), ("proposed", "proposed"), ("provider_timeout", "provider_timeout")],
)
def test_http_verbose_outcome_is_preserved(
    monkeypatch, capsys, provider_outcome, expected_summary
):
    class FakeProvider:
        async def generate(self, messages):
            if provider_outcome == "provider_timeout":
                context = diagnostics.context.get()
                if context is not None:
                    context["provider_outcome"] = "provider_timeout"
                raise ProviderError("sensitive provider error")
            if provider_outcome == "proposed":
                return [
                    SayRadio(
                        type="say_radio",
                        channel="Command",
                        message="private proposed response",
                    )
                ]
            return []

    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    monkeypatch.setenv("LLM_DIAGNOSTICS", "on")
    monkeypatch.setattr("app.main.create_service", lambda: AgentService(FakeProvider()))
    app.state.sessions = SessionStore()
    with TestClient(app) as client:
        response = client.post("/tick", json=TICK, headers={"Authorization": f"Bearer {TOKEN}"})

    assert response.status_code == 200
    output = capsys.readouterr().out.splitlines()
    records = []
    for line in output:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    http_response = next(record for record in records if record["event"] == "http.response")
    assert http_response["outcome"] == (
        "provider_timeout" if provider_outcome == "provider_timeout" else "success"
    )
    assert "summary_result" not in http_response
    assert any(
        "tick.response" in line and f'result="{expected_summary}"' in line for line in output
    )


def test_suppressed_response_keeps_http_outcome_success(monkeypatch, capsys):
    class RepeatingProvider:
        async def generate(self, messages):
            return [SayRadio(type="say_radio", channel="Command", message="private radio message")]

    provider = RepeatingProvider()
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    monkeypatch.setenv("LLM_DIAGNOSTICS", "on")
    monkeypatch.setattr("app.main.create_service", lambda: AgentService(provider))
    app.state.sessions = SessionStore()
    headers = {"Authorization": f"Bearer {TOKEN}"}
    first_tick = {**TICK, "events": [], "action_results": []}
    second_tick = {
        **first_tick,
        "tick_id": 2,
        "action_results": [
            {
                "action_index": 0,
                "type": "say_radio",
                "ok": True,
                "response_tick_id": 1,
            }
        ],
    }

    with TestClient(app) as client:
        assert client.post("/tick", json=first_tick, headers=headers).status_code == 200
        assert client.post("/tick", json=second_tick, headers=headers).status_code == 200

    output = capsys.readouterr().out.splitlines()
    records = []
    for line in output:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    http_responses = [record for record in records if record["event"] == "http.response"]
    assert [record["outcome"] for record in http_responses] == ["success", "success"]
    assert any(
        "tick.response" in line and 'result="suppressed"' in line for line in output
    )


def test_provider_fallback_logs_attempts_without_upstream_content(monkeypatch, summaries):
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    rate_limit = RateLimitError(
        "sensitive upstream response", response=httpx.Response(429, request=request), body=None
    )
    completion = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[]))])
    provider = OpenAICompatibleProvider(
        base_url="http://localhost/v1",
        model="primary",
        fallback_model="backup",
    )
    provider.client.chat.completions.create = AsyncMock(side_effect=[rate_limit, completion])

    assert asyncio.run(provider.generate([{"role": "user", "content": "private prompt"}])) == []

    attempts = [fields for event, _, fields in summaries if event == "provider.attempt"]
    assert [record["attempt"] for record in attempts] == ["primary", "fallback"]
    assert any(
        event == "provider.fallback" and fields["result"] == "rate_limited"
        for event, _, fields in summaries
    )
    assert "sensitive upstream response" not in repr(summaries)
    assert "private prompt" not in repr(summaries)
