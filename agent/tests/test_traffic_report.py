import asyncio

import pytest
from fastapi.testclient import TestClient

from app import diagnostics
from app.main import app
from app.protocol import SayRadio
from app.provider import ProviderError
from app.service import AgentService, SessionStore
from app.traffic_report import MAX_REPORT_CHARS

TOKEN = "bridge-secret-123"
KEY = "provider-secret-456"
TICK = {
    "version": 1,
    "round_id": "round-a",
    "tick_id": 1,
    "laws": [],
    "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
    "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 3},
    "events": [
        {"type": "radio", "time": 1, "source": "Crew", "channel": "Common", "text": "Status?"},
        {"type": "speech", "time": 2, "source": "Unknown", "text": "Help!"},
    ],
}


class Provider:
    def __init__(self):
        self.calls = 0

    async def generate(self, messages):
        self.calls += 1
        return [SayRadio(type="say_radio", channel="Common", message="All clear.")]


@pytest.fixture
def setup(monkeypatch):
    provider = Provider()
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    monkeypatch.setenv("LLM_API_KEY", KEY)
    monkeypatch.setattr("app.main.create_service", lambda: AgentService(provider))
    app.state.sessions = SessionStore()
    return provider


def post(client, payload=TICK, token=TOKEN):
    return client.post("/tick", json=payload, headers={"Authorization": f"Bearer {token}"})


@pytest.mark.parametrize("diagnostics_mode", ["off", "summary", "on"])
def test_report_is_opt_in_and_independent(monkeypatch, capsys, setup, diagnostics_mode):
    monkeypatch.setenv("LLM_DIAGNOSTICS", diagnostics_mode)
    monkeypatch.delenv("LLM_TRAFFIC_REPORT", raising=False)
    with TestClient(app) as client:
        assert post(client).status_code == 200
    assert "traffic.report" not in capsys.readouterr().out

    monkeypatch.setenv("LLM_TRAFFIC_REPORT", "on")
    app.state.sessions = SessionStore()
    with TestClient(app) as client:
        assert post(client).status_code == 200
    lines = [line for line in capsys.readouterr().out.splitlines() if "traffic.report" in line]
    assert len(lines) == 1
    line = lines[0]
    assert 'tick_id=1' in line and 'round_id="round-a"' in line and "request_id=" in line
    assert 'input[0]{type="radio" source="Crew" channel="Common" text="Status?"}' in line
    assert 'input[1]{type="speech" source="Unknown" text="Help!"}' in line
    assert 'proposed[0]{type="say_radio" message="All clear." channel="Common"}' in line
    assert 'result="proposed"' in line and "agent_processing_ms=" in line


def test_report_replay_delayed_results_and_unauthorized(monkeypatch, capsys, setup):
    monkeypatch.setenv("LLM_TRAFFIC_REPORT", "on")
    monkeypatch.setenv("LLM_DIAGNOSTICS", "off")
    next_tick = {
        **TICK,
        "tick_id": 2,
        "events": [],
        "action_results": [
            {"response_tick_id": 1, "action_index": 0, "type": "say_radio", "ok": True},
            {"action_index": 1, "type": "say_radio", "ok": False, "reason": "failed"},
        ],
    }
    with TestClient(app) as client:
        assert post(client, token="wrong").status_code == 401
        assert post(client).status_code == 200
        assert post(client).status_code == 200
        assert post(client, next_tick).status_code == 200
    reports = [line for line in capsys.readouterr().out.splitlines() if "traffic.report" in line]
    assert len(reports) == 3 and setup.calls == 2
    assert 'result="replay"' in reports[1]
    assert 'prior_result[0]{response_tick_id=1 action_index=0 type="say_radio" ok=true}' in reports[2]
    assert 'prior_result[1]{action_index=1 type="say_radio" ok=false reason="failed"}' in reports[2]


@pytest.mark.parametrize("timeout", [True, False])
def test_report_distinguishes_timeout_and_provider_error(monkeypatch, capsys, setup, timeout):
    class FailedProvider:
        async def generate(self, messages):
            if timeout:
                await asyncio.sleep(0.1)
            raise ProviderError("private upstream error")

    monkeypatch.setattr(
        "app.main.create_service",
        lambda: AgentService(FailedProvider(), generation_deadline_seconds=0.001),
    )
    monkeypatch.setenv("LLM_TRAFFIC_REPORT", "true")
    monkeypatch.setenv("LLM_DIAGNOSTICS", "off")
    with TestClient(app) as client:
        assert post(client).json()["actions"] == []
    line = next(line for line in capsys.readouterr().out.splitlines() if "traffic.report" in line)
    assert f'result="{"generation_deadline" if timeout else "provider_error"}"' in line
    assert ("timeout_ms=1" in line) == timeout
    assert "actions=0" in line and "private upstream error" not in line


def test_report_quiet_and_provider_timeout(monkeypatch, capsys, setup):
    class QuietProvider:
        async def generate(self, messages):
            return []

    class TimeoutProvider:
        timeout_seconds = 3

        async def generate(self, messages):
            context = diagnostics.context.get()
            if context is not None:
                context["provider_outcome"] = "provider_timeout"
            raise ProviderError("untrusted detail")

    monkeypatch.setenv("LLM_TRAFFIC_REPORT", "on")
    monkeypatch.setenv("LLM_DIAGNOSTICS", "off")
    monkeypatch.setattr("app.main.create_service", lambda: AgentService(QuietProvider()))
    with TestClient(app) as client:
        assert post(client, {**TICK, "events": []}).status_code == 200
        monkeypatch.setattr("app.main.create_service", lambda: AgentService(TimeoutProvider()))
        assert post(client, {**TICK, "tick_id": 2}).status_code == 200
    reports = [line for line in capsys.readouterr().out.splitlines() if "traffic.report" in line]
    assert 'result="quiet"' in reports[0] and "inputs=0 actions=0" in reports[0]
    assert 'result="provider_timeout"' in reports[1] and "timeout_ms=3000" in reports[1]
    assert "untrusted detail" not in reports[1]


def test_report_escapes_redacts_and_bounds_untrusted_text(monkeypatch, capsys, setup):
    monkeypatch.setenv("LLM_TRAFFIC_REPORT", "1")
    monkeypatch.setenv("LLM_DIAGNOSTICS", "off")
    payload = {
        **TICK,
        "events": [
            {
                "type": "radio",
                "time": i,
                "source": f"Crew\nFAKE {KEY}",
                "text": f"{TOKEN} &amp;#98;ridge-secret-123 {KEY}\nFORGED " + "x" * 425,
            }
            for i in range(50)
        ],
    }
    with TestClient(app) as client:
        assert post(client, payload).status_code == 200
    lines = [line for line in capsys.readouterr().out.splitlines() if "traffic.report" in line]
    assert len(lines) == 1
    line = lines[0]
    assert len(line) <= MAX_REPORT_CHARS
    assert TOKEN not in line and KEY not in line
    assert "[REDACTED]" in line and r"\nFORGED" in line
    assert "omitted_entries=" in line
    assert 'proposed[0]{type="say_radio" message="All clear." channel="Common"}' in line
