import asyncio
import json
import re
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

# Human record lines and DEBUG raw JSON lines share the same envelope:
#   {ISO timestamp} {LEVEL}: {DIRECTION} ({PEER}) - {details}
# Raw details are JSON; human details are space-separated key=value text.
_LINE = re.compile(r"^\S+ (DEBUG|INFO|WARN|ERROR): (TO|FROM|--|[A-Z_]+) \(([A-Z_]+)\) - (.*)$")


def parse(output):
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
    return parsed


def raw_json(lines):
    return [json.loads(item["details"]) for item in lines if item["details"].startswith("{")]


def human_details(lines):
    return [item["details"] for item in lines if not item["details"].startswith("{")]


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
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    # Keep the full dispatch payload on one raw line so its messages/tools can be
    # inspected below; truncation behaviour is covered by a dedicated test.
    monkeypatch.setattr("app.diagnostics.MAX_LINE_CHARS", 1_000_000)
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
    output = capsys.readouterr().out
    lines = parse(output)
    logs = raw_json(lines)
    raw = json.dumps(logs) + output
    for secret in (KEY, TOKEN, "password", "hidden"):
        assert secret not in raw
    assert "[REDACTED]" in raw
    assert [record["event"] for record in logs] == [
        "http.request", "provider.dispatch", "provider.response", "generation.result",
        "http.response", "http.request", "http.response",
    ]
    human = human_details(lines)
    assert any("tick.received" in details for details in human)
    assert any("tick.response" in details for details in human)
    assert any("reset.result" in details for details in human)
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


def test_nested_sensitive_fields_and_bounded_raw_output(monkeypatch, capsys):
    monkeypatch.setenv("LLM_API_KEY", KEY)
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    diagnostics.raw(
        diagnostics.TO, diagnostics.LLM,
        {
            "event": "provider.dispatch",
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
    assert parse(output)[0]["details"].startswith("{")

    capsys.readouterr()
    diagnostics.raw(diagnostics.TO, diagnostics.LLM, {"event": "large", "body": "x" * 100000})
    envelope = json.loads(parse(capsys.readouterr().out)[0]["details"])
    assert envelope["truncated"] is True
    assert isinstance(envelope["preview"], str) and len(envelope["preview"]) < 100000

    # Raw JSON is DEBUG-only: INFO hides it entirely.
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    diagnostics.raw(diagnostics.TO, diagnostics.LLM, {"event": "hidden", "body": KEY})
    assert capsys.readouterr().out == ""


def test_record_line_format_encodes_fields_on_one_line(monkeypatch, capsys):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.setenv("LLM_API_KEY", KEY)
    diagnostics.record(
        "WARN", diagnostics.FROM, diagnostics.LLM,
        tool_call="generation.result",
        result="provider_timeout",
        provider=KEY,
        elapsed_ms=12.5,
        error_type="APITimeoutError",
        suppressed=True,
    )
    output = capsys.readouterr().out
    assert len(output.splitlines()) == 1
    assert re.match(
        r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z WARN: FROM \(LLM\) - ",
        output,
    )
    details = output.split(" - ", 1)[1].strip()
    assert details.startswith("generation.result ")
    assert 'result="provider_timeout"' in details
    assert 'provider="[REDACTED]"' in details
    assert "elapsed_ms=12.5" in details
    assert "suppressed=true" in details


def test_record_collapses_line_breaks_into_a_single_line(monkeypatch, capsys):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    diagnostics.record(
        "INFO", diagnostics.TO, diagnostics.TGS,
        tool_call="tick.event",
        message="one\ntwo\r\nthree",
        speaker="Crew\nERROR forged",
        event_count=3,
        camera_destinations=42,
        camera_destinations_truncated=True,
    )
    output = capsys.readouterr().out
    assert len(output.splitlines()) == 1
    assert 'tick.event "one two three"' in output
    assert 'speaker="Crew ERROR forged"' in output
    assert "event_count=3" in output
    assert "camera_destinations=42" in output
    assert "camera_destinations_truncated=true" in output


def test_log_level_environment_controls_visibility(monkeypatch, capsys):
    # Default is INFO: INFO and above print, DEBUG hidden.
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    expected = {"DEBUG": [], "INFO": ["INFO"], "WARN": ["WARN"], "ERROR": ["ERROR"]}
    for level in ("DEBUG", "INFO", "WARN", "ERROR"):
        capsys.readouterr()
        diagnostics.record(level, diagnostics.TO, diagnostics.TGS, tool_call="probe")
        levels = [item["level"] for item in parse(capsys.readouterr().out)]
        assert levels == expected[level], level

    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    capsys.readouterr()
    diagnostics.record("DEBUG", diagnostics.TO, diagnostics.TGS, tool_call="probe")
    diagnostics.raw(diagnostics.TO, diagnostics.TGS, {"event": "probe"})
    levels = [item["level"] for item in parse(capsys.readouterr().out)]
    assert levels == ["DEBUG", "DEBUG"]

    # "WARNING" is an accepted alias of WARN; unknown values fall back to INFO.
    monkeypatch.setenv("LOG_LEVEL", " warning ")
    assert diagnostics.log_level() == "WARN"
    monkeypatch.setenv("LOG_LEVEL", "bogus")
    assert diagnostics.log_level() == "INFO"
    monkeypatch.setenv("LOG_LEVEL", "")
    assert diagnostics.log_level() == "INFO"


def test_error_level_hides_everything_below_it(monkeypatch, capsys):
    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    for level in ("DEBUG", "INFO", "WARN"):
        diagnostics.record(level, diagnostics.TO, diagnostics.TGS, tool_call="probe")
    diagnostics.raw(diagnostics.TO, diagnostics.TGS, {"event": "probe"})
    diagnostics.record("ERROR", diagnostics.TO, diagnostics.TGS, tool_call="probe")
    lines = parse(capsys.readouterr().out)
    assert [item["level"] for item in lines] == ["ERROR"]


def test_boot_message_reports_model_fallback_and_endpoint(monkeypatch, capsys):
    from app import main

    main.create_service.cache_clear()
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    monkeypatch.setenv("LLM_MODEL", "primary-model")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "fallback-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://models.example/v1")
    monkeypatch.setenv("LLM_API_KEY", "")
    try:
        main.create_service()
    finally:
        main.create_service.cache_clear()
    output = capsys.readouterr().out
    lines = parse(output)
    boot = [item for item in lines if "agent.boot" in item["details"]]
    assert len(boot) == 1
    assert boot[0]["level"] == "INFO"
    assert boot[0]["peer"] == "AGENT"
    assert boot[0]["direction"] == "--"
    details = boot[0]["details"]
    assert 'model="primary-model"' in details
    assert 'fallback_model="fallback-model"' in details
    assert 'endpoint="https://models.example/v1"' in details
    assert 'log_level="INFO"' in details


def _boot_service(monkeypatch, log_level="INFO"):
    """Create the cached service with a fixed provider environment at one log level."""
    from app import main

    main.create_service.cache_clear()
    monkeypatch.setenv("LOG_LEVEL", log_level)
    monkeypatch.setenv("LLM_MODEL", "primary-model")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "fallback-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://models.example/v1")
    monkeypatch.setenv("LLM_API_KEY", "")
    try:
        main.create_service()
    finally:
        main.create_service.cache_clear()


def test_boot_message_lists_all_tool_names(monkeypatch, capsys):
    from app.provider import tool_names, tool_schema_bytes

    _boot_service(monkeypatch)
    lines = parse(capsys.readouterr().out)
    tools_lines = [item for item in lines if "agent.tools" in item["details"]]
    assert len(tools_lines) == 1
    assert tools_lines[0]["level"] == "INFO"
    assert tools_lines[0]["peer"] == "AGENT"
    assert tools_lines[0]["direction"] == "--"
    names = tool_names()
    expected_fields = " ".join(
        [f"tools={len(names)}", f"definitions_bytes={tool_schema_bytes()}"]
        + [f'tool_{index:02d}="{name}"' for index, name in enumerate(names)]
    )
    # Every name must appear complete and sorted; nothing may be truncated.
    assert expected_fields in tools_lines[0]["details"]


def test_boot_tools_line_respects_error_level(monkeypatch, capsys):
    _boot_service(monkeypatch, log_level="ERROR")
    output = capsys.readouterr().out
    assert "agent.tools" not in output
    assert all("agent.tools" not in item["details"] for item in parse(output))


def test_deeply_nested_round_id_does_not_break_reset(monkeypatch, capsys):
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    round_id = "[" * 600 + "0" + "]" * 600

    with TestClient(app) as client:
        response = client.post(
            "/reset",
            json={"version": 1, "round_id": round_id},
            headers={"Authorization": "Bearer " + TOKEN},
        )

    assert response.status_code == 200
    logs = raw_json(parse(capsys.readouterr().out))
    assert "[maximum diagnostic depth exceeded]" in json.dumps(logs)


@pytest.mark.parametrize("content_length_header", [True, False])
def test_oversized_request_rejections_are_traced_without_body(
    monkeypatch, capsys, content_length_header
):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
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

    lines = parse(capsys.readouterr().out)
    logs = raw_json(lines)
    assert [record["event"] for record in logs] == ["http.request", "http.response"]
    assert logs[0]["body"] == "[request body omitted: too large]"
    assert logs[1]["status"] == 413
    assert logs[1]["outcome"] == "payload_too_large"
    assert "oversized-body-secret" not in json.dumps(logs)
    assert any("http.response" in details and "payload_too_large" in details
               for details in human_details(lines))
    assert sent[0]["status"] == 413


@pytest.mark.parametrize("failure", ["timeout", "deadline", "fallback"])
def test_failures_and_fallback_are_correlated_and_safe(monkeypatch, capsys, failure):
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    monkeypatch.setenv("LLM_API_KEY", KEY)
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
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
    output = capsys.readouterr().out
    lines = parse(output)
    logs = raw_json(lines)
    human = human_details(lines)
    assert KEY not in output and TOKEN not in output
    assert KEY not in json.dumps(logs) and TOKEN not in json.dumps(logs)
    attempts = [r for r in logs if r["event"] == "provider.response"]
    results = [details for details in human if "generation.result" in details]
    assert len(results) == 1
    if failure == "fallback":
        assert [r["attempt"] for r in attempts] == ["primary", "fallback"]
        assert attempts[0]["status"] == 429
        assert attempts[1]["outcome"] == "success"
        assert any("provider.fallback" in details for details in human)
        assert any('result="proposed"' in details for details in results)
        assert response.json()["actions"]
    else:
        assert 'result="provider_timeout"' in results[0] if failure == "timeout" else True
        if failure == "timeout":
            assert 'result="provider_timeout"' in results[0]
            assert attempts[0]["outcome"] == "provider_timeout"
        else:
            assert 'result="generation_deadline"' in results[0]
            assert attempts[0]["outcome"] == "cancelled"
        assert response.status_code == 200 and response.json()["actions"] == []


def test_escaped_secrets_and_ordinary_bracketed_text(monkeypatch, capsys):
    key = 'key\\with"quotes'
    monkeypatch.setenv("LLM_API_KEY", key)
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    diagnostics.raw(
        diagnostics.TO, diagnostics.LLM,
        {
            "event": "provider.dispatch",
            "prompt": "laws: " + json.dumps([{"text": key}]),
            "text": 'ordinary {"password": "prefix\\\"suffix"}',
            "escaped": 'nested {\\"authorization\\":\\"not-configured\\"}',
            "messages": ["[Common] Engine room needs help", "{station} is on fire"],
        },
    )
    output = capsys.readouterr().out
    for secret in (key, json.dumps(key)[1:-1], "prefix", "suffix", "not-configured"):
        assert secret not in output
    record = json.loads(parse(output)[0]["details"])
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