import json
import runpy
import threading
from pathlib import Path
from urllib.request import urlopen

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.provider import OpenAICompatibleProvider
from app.service import AgentService, SessionStore

SMOKE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tools/smoke/mock_provider.py"))
TICK = {
    "version": 1,
    "tick_id": 1,
    "round_id": "smoke-round",
    "laws": [{"kind": "inherent", "text": "Assist crew."}],
    "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
    "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 1},
    "events": [{
        "type": "radio", "time": 1, "source": "Test crew", "channel": "Common",
        "text": "[smoke] respond",
    }],
}


@pytest.fixture
def smoke_provider():
    server = SMOKE["SmokeServer"](("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_synthetic_radio_and_action_results_through_real_provider_http(monkeypatch, smoke_provider):
    monkeypatch.setenv("AGENT_TOKEN", "smoke-test-token")
    monkeypatch.setenv("LLM_DIAGNOSTICS", "off")
    provider = OpenAICompatibleProvider(base_url=f"{smoke_provider}/v1", model="smoke")
    service = AgentService(provider)
    monkeypatch.setattr("app.main.create_service", lambda: service)
    monkeypatch.setattr(app.state, "sessions", SessionStore())
    headers = {"Authorization": "Bearer smoke-test-token"}

    with TestClient(app) as client:
        assert client.post("/reset", json={"version": 1}, headers=headers).json() == {"ok": True}
        response = client.post("/tick", json=TICK, headers=headers)
        assert response.status_code == 200
        assert response.json()["actions"] == [{
            "type": "say_radio", "channel": "Common", "message": "[smoke] acknowledged"
        }]
        for tick_id, reason in enumerate(("invalid_channel", "network_unavailable"), start=2):
            payload = {
                **TICK, "tick_id": tick_id, "events": [],
                "action_results": [{
                    "action_index": 0, "type": "say_radio", "ok": False, "reason": reason,
                }],
            }
            response = client.post("/tick", json=payload, headers=headers)
            assert response.status_code == 200
            assert response.json()["actions"] == []

    with urlopen(f"{smoke_provider}/observations") as response:
        observations = json.load(response)
    assert len(observations) == 3
    assert observations[0]["events"][0]["text"].endswith(">[smoke] respond</crew_radio>")
    assert [observation["action_results"][0]["reason"] for observation in observations[1:]] == [
        "invalid_channel", "network_unavailable"
    ]
