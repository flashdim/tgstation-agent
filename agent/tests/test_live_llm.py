"""Opt-in integration probe against a real OpenAI-compatible local model."""

import os
import time

import pytest
from fastapi.testclient import TestClient

from app.main import app, create_service
from app.protocol import TickResponse
from app.service import SessionStore

pytestmark = pytest.mark.skipif(
    os.getenv("TGAGENT_LIVE_LLM") != "1",
    reason="set TGAGENT_LIVE_LLM=1 to probe a running local model",
)


@pytest.mark.parametrize("attempt", range(1, 4))
def test_real_model_returns_radio_action(monkeypatch, attempt):
    assert os.getenv("LLM_BASE_URL"), "LLM_BASE_URL must point to the running model"
    assert os.getenv("LLM_MODEL"), "LLM_MODEL must match the model server alias"
    # CPU-only CI inference (cold start included) is far slower than the production budget.
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "180")
    monkeypatch.setenv("LLM_DEADLINE_SECONDS", "185")
    monkeypatch.setenv("AGENT_TOKEN", "local-integration-test")
    create_service.cache_clear()
    app.state.sessions = SessionStore()
    payload = {
        "version": 1,
        "tick_id": 1,
        "round_id": f"local-llm-probe-{attempt}",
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
    try:
        with TestClient(app) as client:
            started = time.monotonic()
            response = client.post(
                "/tick",
                json=payload,
                headers={"Authorization": "Bearer local-integration-test"},
            )
            elapsed = time.monotonic() - started
        print(f"local model tick {attempt}: {elapsed:.3f}s")
        response.raise_for_status()
        tick = TickResponse.model_validate(response.json())
        assert tick.tick_id == 1
        assert tick.actions, "model returned no valid actions; inspect provider warnings"
        assert any(action.type == "say_radio" for action in tick.actions), tick.actions
    finally:
        create_service.cache_clear()
