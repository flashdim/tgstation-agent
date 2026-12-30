import asyncio
import re
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import RateLimitError

from app import diagnostics
from app.main import app
from app.protocol import ActionResult, SayRadio, TickRequest
from app.provider import OpenAICompatibleProvider, ProviderError, ProviderTimeoutError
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

_LINE = re.compile(
    r"^\S+ (DEBUG|INFO|WARN|ERROR): (TO|FROM|--|[A-Z_]+) \(([A-Z_]+)\) - (.*)$"
)


@pytest.fixture
def lines(monkeypatch):
    """Capture printed log lines; tests choose the LOG_LEVEL they need."""

    class Lines:
        output = ""
        all: ClassVar[list[dict]] = []
        human: ClassVar[list[dict]] = []
        raw: ClassVar[list[dict]] = []

        def read(self, capsys):
            output = capsys.readouterr().out
            parsed = []
            for line in output.splitlines():
                match = _LINE.match(line)
                if match:
                    parsed.append(
                        {
                            "level": match.group(1),
                            "direction": match.group(2),
                            "peer": match.group(3),
                            "details": match.group(4),
                        }
                    )
            self.output = output
            self.all = parsed
            self.human = [item for item in parsed if not item["details"].startswith("{")]
            self.raw = [item for item in parsed if item["details"].startswith("{")]
            return parsed

    return Lines()


@pytest.fixture(autouse=True)
def _keep_proactive_compaction_off(monkeypatch):
    """Pin legacy behavior: these tests exercise the async budget-eviction summarizer.

    Proactive compaction (LLM_COMPACT_KEEP_TURNS, default on since #217) folds older pairs
    synchronously before eviction can schedule reactive summary jobs. Its own coverage lives
    in tests/test_round_compaction.py.
    """
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", "0")




def test_tick_event_log_flags_automated_broadcast(monkeypatch, lines, capsys):
    class FakeProvider:
        async def generate(self, messages):
            return []

    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setattr(
        "app.main.create_service", lambda: AgentService(FakeProvider())
    )
    app.state.sessions = SessionStore()
    tick = {
        **TICK,
        "tick_id": 2,
        "events": [
            {
                "type": "radio",
                "time": 1,
                "source": "The Automated Announcement System",
                "job": "Machine",
                "channel": "Supply",
                "text": "Weather front imminent, find shelter immediately.",
            },
            {
                "type": "radio",
                "time": 2,
                "source": "Crew",
                "job": "Atmospheric Technician",
                "channel": "Supply",
                "text": "what front?",
            },
        ],
    }
    with TestClient(app) as client:
        response = client.post("/tick", json=tick, headers={"Authorization": f"Bearer {TOKEN}"})

    assert response.status_code == 200
    lines.read(capsys)
    event_lines = [
        item["details"] for item in lines.human if "tick.event" in item["details"]
    ]
    assert any('no_response="true"' in details for details in event_lines)
    # Only the Machine voice carries the marker; crew voices never do.
    assert sum('no_response="true"' in details for details in event_lines) == 1


def test_tick_logs_bounded_event_metadata_and_separate_results(
    monkeypatch, lines, capsys
):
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
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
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
    lines.read(capsys)
    human = [item["details"] for item in lines.human]
    assert any("tick.event" in details and 'source="radio"' in details
               and 'channel="Command"' in details and 'speaker="Crew"' in details
               for details in human)
    assert any("tick.event" in details and 'source="speech"' in details
               and "speaker" not in details
               for details in human)
    assert any(
        "action.result" in details
        and 'result="failure"' in details
        and "response_tick_id=7" in details
        and "action_index=0" in details
        and 'reason="invalid_channel"' in details
        for details in human
    )
    assert any(
        "generation.result" in details
        and 'result="proposed"' in details
        and "action_count=1" in details
        for details in human
    )
    assert any(
        "tick.response" in details
        and 'result="proposed"' in details
        and "action_count=1" in details
        for details in human
    )
    assert any("tick.replay" in details and 'result="cached"' in details
               for details in human)
    assert any(
        "tick.replay" in item["details"] and 'result="conflict"' in item["details"]
        and item["level"] == "WARN"
        for item in lines.human
    )
    assert any("tick.result" in details and 'result="conflict"' in details
               for details in human)
    assert any("reset.result" in details and 'result="success"' in details
               for details in human)
    # Player text only appears in DEBUG raw JSON bodies, never in summary lines.
    for secret in ("private player text", "another private message",
                   "private proposed response"):
        assert not any(secret in details for details in human)
        assert any(secret in item["details"] for item in lines.raw)


def test_generation_outcomes_distinguish_provider_timeout_and_deadline(lines, capsys):
    class ProviderTimedOut:
        async def generate(self, messages):
            raise ProviderTimeoutError("raw provider error")

    class SlowProvider:
        async def generate(self, messages):
            await asyncio.sleep(0.03)
            return []

    class BrokenProvider:
        async def generate(self, messages):
            raise RuntimeError("sensitive unknown failure")

    async def exercise():
        payload = TickRequest.model_validate({**TICK, "events": [], "action_results": []})
        await AgentService(ProviderTimedOut()).process_tick(payload, SessionStore())
        await AgentService(SlowProvider(), generation_deadline_seconds=0.001).process_tick(
            payload.model_copy(update={"tick_id": 2}), SessionStore()
        )
        with pytest.raises(RuntimeError, match="sensitive unknown failure"):
            await AgentService(BrokenProvider()).process_tick(
                payload.model_copy(update={"tick_id": 3}), SessionStore()
            )

    asyncio.run(exercise())

    lines.read(capsys)
    generation = [
        item
        for item in lines.human
        if "generation.result" in item["details"]
    ]
    results = [
        re.search(r'result="([^"]+)"', item["details"]).group(1)
        for item in generation
    ]
    assert results == ["provider_timeout", "generation_deadline", "unknown_error"]
    assert [item["level"] for item in generation] == ["WARN", "WARN", "ERROR"]
    assert "raw provider error" not in lines.output
    assert "sensitive unknown failure" not in lines.output


def test_in_flight_replay_keeps_its_summary_state(monkeypatch, lines, capsys):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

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
    lines.read(capsys)
    assert any(
        "tick.replay" in item["details"] and 'result="in_flight"' in item["details"]
        for item in lines.human
    )


def test_repeat_guard_logs_suppression_without_message_content(monkeypatch, lines, capsys):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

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
    lines.read(capsys)
    suppression = next(
        item
        for item in lines.human
        if "communication.suppressed" in item["details"]
    )
    assert suppression["level"] == "WARN"
    assert 'result="duplicate"' in suppression["details"]
    assert 'channel="Command"' in suppression["details"]
    # Message bodies appear only in DEBUG raw JSON lines, never in human lines.
    assert not any("private radio message" in item["details"] for item in lines.human)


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

    monkeypatch.setenv("LOG_LEVEL", "INFO")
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
    monkeypatch.setenv("LOG_LEVEL", "INFO")

    with pytest.raises(ProviderError):
        asyncio.run(provider.generate([{"role": "user", "content": "private prompt"}]))

    output = capsys.readouterr().out
    assert "WARN: FROM (LLM) - provider.result" in output
    assert 'result="provider_error"' in output
    assert "WARN: TO (LLM) - provider.fallback" in output
    assert 'primary_model="primary"' in output
    assert 'fallback_model="backup"' in output
    # Upstream error text may appear as the bounded error_summary field; the
    # request body never does at INFO level.
    assert "private prompt" not in output
    assert all(
        "error_summary" in line for line in output.splitlines()
        if "sensitive upstream response" in line
    )


def test_error_level_hides_lower_levels(monkeypatch, capsys):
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
    monkeypatch.setenv("LOG_LEVEL", " ERROR ")

    asyncio.run(
        AgentService(BrokenProvider()).process_tick(
            TickRequest.model_validate({**TICK, "events": [], "action_results": []}),
            SessionStore(),
        )
    )
    asyncio.run(fallback_provider.generate([{"role": "user", "content": "prompt"}]))

    output = capsys.readouterr().out
    levels = [line.split(maxsplit=1)[1].split(":", 1)[0] for line in output.splitlines()]
    assert levels and set(levels) == {"ERROR"}
    assert any("provider_error" in line for line in output.splitlines())
    # The fallback switch and success lines are WARN/INFO and must be hidden.
    assert "provider.fallback" not in output
    assert "provider.attempt" not in output


def test_debug_level_keeps_detailed_provider_and_generation_diagnostics(monkeypatch, capsys):
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    rate_limit = RateLimitError(
        "sensitive upstream response", response=httpx.Response(429, request=request), body=None
    )
    provider = OpenAICompatibleProvider(base_url="http://localhost/v1", model="primary")
    provider.client.chat.completions.create = AsyncMock(side_effect=rate_limit)
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    async def exercise():
        payload = TickRequest.model_validate({**TICK, "events": [], "action_results": []})
        return await AgentService(provider).process_tick(payload, SessionStore())

    response = asyncio.run(exercise())
    output = capsys.readouterr().out
    assert response.actions == []
    assert '"event":"provider.dispatch"' in output
    assert "WARN: FROM (LLM) - provider.result" in output
    assert 'error_type="RateLimitError"' in output
    assert "status=429" in output
    assert all(
        "error_summary" in line for line in output.splitlines()
        if "sensitive upstream response" in line
    )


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
                raise ProviderTimeoutError("sensitive provider error")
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
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setattr("app.main.create_service", lambda: AgentService(FakeProvider()))
    app.state.sessions = SessionStore()
    with TestClient(app) as client:
        response = client.post("/tick", json=TICK, headers={"Authorization": f"Bearer {TOKEN}"})

    assert response.status_code == 200
    output = capsys.readouterr().out
    expected_outcome = "provider_timeout" if provider_outcome == "provider_timeout" else "success"
    assert any(
        '"event":"http.response"' in line and f'"outcome":"{expected_outcome}"' in line
        for line in output.splitlines()
    )
    assert any(
        "tick.response" in line and f'result="{expected_summary}"' in line
        for line in output.splitlines()
    )


def test_suppressed_response_keeps_http_outcome_success(monkeypatch, capsys):
    class RepeatingProvider:
        async def generate(self, messages):
            return [SayRadio(type="say_radio", channel="Command", message="private radio message")]

    provider = RepeatingProvider()
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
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

    output = capsys.readouterr().out
    assert output.count('"event":"http.response"') == 2
    assert '"outcome":"success"' in output
    assert any(
        "tick.response" in line and 'result="suppressed"' in line
        for line in output.splitlines()
    )


def test_provider_fallback_logs_attempts_without_upstream_content(monkeypatch, capsys):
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
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    assert asyncio.run(provider.generate([{"role": "user", "content": "private prompt"}])) == []

    output = capsys.readouterr().out
    attempts = re.findall(r"provider\.attempt provider=\"openai_compatible\" attempt=\"(\w+)\"", output)
    assert attempts == ["primary", "fallback"]
    fallback = next(
        line for line in output.splitlines() if "provider.fallback" in line
    )
    assert " WARN: " in fallback
    assert 'primary_model="primary"' in fallback
    assert 'fallback_model="backup"' in fallback
    # Upstream error text may appear as a bounded error_summary field; the
    # request body only appears in DEBUG raw JSON lines.
    assert all(
        "error_summary" in line for line in output.splitlines()
        if "sensitive upstream response" in line
    )
    assert all(
        '"event":' in line for line in output.splitlines()
        if "private prompt" in line
    )