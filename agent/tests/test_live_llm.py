"""Opt-in integration probe against the configured real provider."""

import os
import time

import pytest
from fastapi.testclient import TestClient

from app.main import app, create_service
from app.protocol import TickResponse
from app.provider import GeminiLiveProvider, OpenAICompatibleProvider
from app.service import SessionStore

pytestmark = pytest.mark.skipif(
    os.getenv("TGAGENT_LIVE_LLM") != "1",
    reason="set TGAGENT_LIVE_LLM=1 to probe a real model",
)


@pytest.mark.parametrize("attempt", range(1, 4))
def test_real_model_returns_radio_action(monkeypatch, attempt):
    assert os.getenv("LLM_BASE_URL"), "LLM_BASE_URL must identify the configured provider"
    assert os.getenv("LLM_MODEL"), "LLM_MODEL must identify the configured model"
    provider_kind = os.getenv("TGAGENT_PROBE_PROVIDER")
    assert provider_kind in {"gemini-live", "openai"}, "set TGAGENT_PROBE_PROVIDER"
    monkeypatch.setenv("AGENT_TOKEN", "local-integration-test")
    create_service.cache_clear()
    app.state.sessions = SessionStore()
    payload = {
        "version": 1,
        "tick_id": 1,
        "round_id": f"llm-probe-{attempt}",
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
            provider = create_service().provider
            expected = GeminiLiveProvider if provider_kind == "gemini-live" else OpenAICompatibleProvider
            assert isinstance(provider, expected), "configured provider does not match the probe"
            try:
                started = time.monotonic()
                response = client.post(
                    "/tick",
                    json=payload,
                    headers={"Authorization": "Bearer local-integration-test"},
                )
                elapsed = time.monotonic() - started
                responses = [(1, response, elapsed)]
                if provider_kind == "gemini-live":
                    payload["tick_id"] = 2
                    payload["events"] = [
                        {
                            "type": "radio",
                            "time": 2,
                            "source": "Botanist",
                            "channel": "Common",
                            "text": (
                                "AI, please say 'The garden is flourishing' "
                                "on the Common radio channel."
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
            finally:
                if isinstance(provider, OpenAICompatibleProvider):
                    # Close pooled connections before TestClient shuts down their event loop.
                    assert client.portal is not None
                    client.portal.call(provider.client.close)
        for tick_id, response, elapsed in responses:
            print(f"model attempt {attempt}, tick {tick_id}: {elapsed:.3f}s")
            response.raise_for_status()
            tick = TickResponse.model_validate(response.json())
            assert tick.tick_id == tick_id
            assert tick.actions, "model returned no valid actions; inspect provider warnings"
            assert any(
                action.type == "say_radio" and action.channel == "Common" and action.message.strip()
                for action in tick.actions
            ), tick.actions
    finally:
        create_service.cache_clear()
