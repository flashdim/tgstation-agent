import asyncio
import json
import time
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APITimeoutError, RateLimitError
from openai.types.chat import ChatCompletion

from app import diagnostics
from app.main import BodySizeLimitMiddleware, app
from app.protocol import TickRequest
from app.provider import OpenAICompatibleProvider
from app.service import AgentService, SessionStore

KEY = "provider-sentinel-123"
TOKEN = "bridge-sentinel-456"
TICK = {
    "version": 1,
    "tick_id": 7,
    "round_id": "round-a",
    "laws": [{"kind": "inherent", "number": 1, "text": "Protect humans."}],
    "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
    "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 3},
    "events": [{"type": "radio", "time": 1, "source": "Crew", "text": "Hello"}],
}


def records(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def completion():
    return ChatCompletion.model_validate(
        {
            "id": "test",
            "created": 1,
            "model": "primary",
            "object": "chat.completion",
            "choices": [{
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": f"Response {KEY}",
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "say_radio",
                            "arguments": json.dumps({
                                "type": "say_radio", "channel": "Common", "message": TOKEN
                            }),
                        },
                    }],
                },
            }],
        }
    )


@pytest.mark.parametrize("base_url", [
    "https://cloud.example/v1", "http://local.example/v1"
])
def test_correlated_tick_and_reset_records_are_redacted(monkeypatch, capsys, base_url):
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    monkeypatch.setenv("LLM_API_KEY", KEY)
    provider = OpenAICompatibleProvider(base_url=base_url, model="primary", api_key=KEY)
    provider.client.chat.completions.create = AsyncMock(return_value=completion())
    monkeypatch.setattr("app.main.create_service", lambda: AgentService(provider))
    app.state.sessions = SessionStore()
    payload = {
        **TICK,
        "events": [{
            "type": "speech",
            "time": 1,
            "text": f"{KEY} {TOKEN} https://" + "username:password@" + "example.com/path?key=hidden",
            "event_id": "utteranceLogSentinel_X",
        }],
    }

    with TestClient(app) as client:
        response = client.post("/tick", json=payload, headers={"Authorization": "Bearer " + TOKEN})
        reset = client.post(
            "/reset", json={"version": 1, "round_id": "round-a"},
            headers={"Authorization": "Bearer " + TOKEN},
        )
        client.get("/health")
    assert response.status_code == 200 and response.json()["actions"][0]["message"] == TOKEN
    assert reset.status_code == 200
    logs = records(capsys)
    raw = json.dumps(logs)
    for secret in (KEY, TOKEN, "password", "hidden"):
        assert secret not in raw
    assert "[REDACTED]" in raw
    assert [r["event"] for r in logs] == [
        "http.request", "provider.dispatch", "provider.response", "generation.result",
        "http.response", "http.request", "http.response",
    ]
    assert len({r["request_id"] for r in logs[:5]}) == 1
    assert logs[1]["messages"] and logs[1]["tools"]
    assert logs[0]["body"]["events"][0]["event_id"] == "utteranceLogSentinel_X"
    assert 'event_id="utteranceLogSentinel_X"' in json.loads(
        logs[1]["messages"][-1]["content"]
    )["events"][0]["text"]
    assert logs[2]["body"]["choices"][0]["message"]["tool_calls"]
    assert logs[3]["actions"][0]["type"] == "say_radio"
    assert logs[4]["outcome"] == "success" and logs[4]["status"] == 200
    assert logs[4]["body"]["actions"][0]["message"] == "[REDACTED]"


def test_event_ids_remain_visible_while_credentials_are_redacted(monkeypatch):
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    safe = diagnostics.sanitize({
        "event_id": "utterance_1",
        "serialized": json.dumps({"event_id": "utterance_1", "authorization": TOKEN}),
        "wrapper": '<crew_speech event_id="utterance_1">Hello</crew_speech>',
    })
    assert safe["event_id"] == "utterance_1"
    assert json.loads(safe["serialized"]) == {
        "event_id": "utterance_1", "authorization": "[REDACTED]"
    }
    assert safe["wrapper"] == '<crew_speech event_id="utterance_1">Hello</crew_speech>'


def test_nested_sensitive_fields_and_bounded_output(monkeypatch, capsys):
    monkeypatch.setenv("LLM_API_KEY", KEY)
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    diagnostics.emit(
        "test",
        body={
            "nested": {"Authorization": "Bearer " + TOKEN, "X-API-Key": "other-key"},
            "encoded": json.dumps({"proxy-authorization": "other-auth", "message": KEY}),
            "url": "https://" + "username:pass@" + "example.com/path?credential=unknown",
            "text": 'embedded {"Authorization": "Bearer ' + "another-secret" + '"}',
        },
    )
    output = capsys.readouterr().out
    for secret in (
        KEY, TOKEN, "other-key", "other-auth", "username", "pass", "unknown", "another-secret"
    ):
        assert secret not in output
    assert "[REDACTED]" in output
    diagnostics.emit("large", body="x" * 100000)
    output = capsys.readouterr().out
    assert len(output) <= diagnostics.MAX_RECORD_CHARS
    assert json.loads(output)["truncated"] is True
    monkeypatch.setenv("LLM_DIAGNOSTICS", "off")
    diagnostics.emit("disabled", body=KEY)
    assert capsys.readouterr().out == ""


def test_escaped_secrets_and_ordinary_bracketed_text(monkeypatch, capsys):
    key = 'key\\with"quotes'
    monkeypatch.setenv("LLM_API_KEY", key)
    diagnostics.emit(
        "test",
        prompt="laws: " + json.dumps([{"text": key}]),
        text='ordinary {"password": "prefix\\\"suffix"}',
        escaped='nested {\\"authorization\\":\\"not-configured\\"}',
        messages=["[Common] Engine room needs help", "{station} is on fire"],
    )
    output = capsys.readouterr().out
    for secret in (key, json.dumps(key)[1:-1], "prefix", "suffix", "not-configured"):
        assert secret not in output
    record = json.loads(output)
    assert "[REDACTED]" in record["prompt"]
    assert record["messages"] == ["[Common] Engine room needs help", "{station} is on fire"]
    assert record["escaped"] == "[embedded escaped sensitive data omitted]"


def test_url_credentials_with_apostrophes_and_linear_sensitive_key_scan():
    url = "https://" + "username:alpha" + "'omega@" + "example.com/path"
    safe = diagnostics.sanitize({"url": url})
    assert "username" not in json.dumps(safe)
    assert "alpha" not in json.dumps(safe)
    assert "omega" not in json.dumps(safe)
    assert safe["url"].startswith("https://[REDACTED]@example.com/")

    text = "a-" * 12_000
    started = time.perf_counter()
    assert diagnostics.sanitize(text) == text
    assert time.perf_counter() - started < 1


def test_html_escaped_crew_message_credentials_are_redacted():
    payload = TickRequest.model_validate(
        {
            **TICK,
            "events": [{
                **TICK["events"][0],
                "text": json.dumps(
                    {"Authorization": "Bearer " + "header" + "-sentinel"}
                ),
            }],
        }
    )
    message = AgentService(None)._user_message(payload)
    safe = diagnostics.sanitize({"messages": [{"content": message}]})

    assert "header" + "-sentinel" not in json.dumps(safe)
    assert "[REDACTED]" in json.dumps(safe)


def test_deeply_nested_round_id_does_not_break_reset(monkeypatch, capsys):
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    round_id = "[" * 600 + "0" + "]" * 600

    with TestClient(app) as client:
        response = client.post(
            "/reset",
            json={"version": 1, "round_id": round_id},
            headers={"Authorization": "Bearer " + TOKEN},
        )

    assert response.status_code == 200
    logs = records(capsys)
    assert "[maximum diagnostic depth exceeded]" in json.dumps(logs)


@pytest.mark.parametrize("content_length_header", [True, False])
def test_oversized_request_rejections_are_traced_without_body(
    capsys, content_length_header
):
    middleware = BodySizeLimitMiddleware(app=None, max_bytes=16)
    oversized_body = b"oversized-body-secret" + b"x" * 32
    headers = (
        [(b"content-length", str(len(oversized_body)).encode("ascii"))]
        if content_length_header
        else []
    )
    messages = [{"type": "http.request", "body": oversized_body, "more_body": False}]
    sent = []

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    asyncio.run(
        middleware(
            {"type": "http", "method": "POST", "path": "/tick", "headers": headers},
            receive,
            send,
        )
    )

    logs = records(capsys)
    assert [record["event"] for record in logs] == ["http.request", "http.response"]
    assert logs[0]["body"] == "[request body omitted: too large]"
    assert logs[1]["status"] == 413
    assert logs[1]["outcome"] == "payload_too_large"
    assert "oversized-body-secret" not in json.dumps(logs)
    assert sent[0]["status"] == 413


@pytest.mark.parametrize("failure", ["timeout", "deadline", "fallback"])
def test_failures_and_fallback_are_correlated_and_safe(monkeypatch, capsys, failure):
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    monkeypatch.setenv("LLM_API_KEY", KEY)
    provider = OpenAICompatibleProvider(
        base_url="http://local.example/v1", model="primary", fallback_model="backup", api_key=KEY
    )
    request = httpx.Request("POST", "http://local.example/v1")
    rate_limit = RateLimitError(
        f"upstream {KEY}", response=httpx.Response(429, request=request), body=None
    )

    async def create(**kwargs):
        if failure == "fallback" and kwargs["model"] == "primary":
            raise rate_limit
        if failure == "timeout":
            raise APITimeoutError(request=request)
        if failure == "deadline":
            await asyncio.sleep(10)
        return completion()

    provider.client.chat.completions.create = AsyncMock(side_effect=create)
    monkeypatch.setattr(
        "app.main.create_service", lambda: AgentService(provider, generation_deadline_seconds=0.01)
    )
    app.state.sessions = SessionStore()
    with TestClient(app) as client:
        response = client.post("/tick", json=TICK, headers={"Authorization": "Bearer " + TOKEN})
    logs = records(capsys)
    assert KEY not in json.dumps(logs) and TOKEN not in json.dumps(logs)
    attempts = [r for r in logs if r["event"] == "provider.response"]
    result = next(r for r in logs if r["event"] == "generation.result")
    if failure == "fallback":
        assert [r["attempt"] for r in attempts] == ["primary", "fallback"]
        assert attempts[0]["status"] == 429
        assert result["outcome"] == "success"
        assert response.json()["actions"]
    else:
        assert result["outcome"] == (
            "provider_timeout" if failure == "timeout" else "generation_deadline"
        )
        assert attempts[0]["outcome"] == (
            "provider_timeout" if failure == "timeout" else "cancelled"
        )
        assert response.status_code == 200 and response.json()["actions"] == []
