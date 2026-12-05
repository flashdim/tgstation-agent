"""Opt-in real-provider observation for synthetic quiet-tick repeat behavior."""

import json
import os
from difflib import SequenceMatcher

import pytest
from fastapi.testclient import TestClient

from app.main import app, create_service
from app.protocol import TickResponse
from app.provider import OpenAICompatibleProvider
from app.service import SessionStore

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_EVAL") != "1",
    reason="set RUN_LIVE_EVAL=1 to make two potentially billable provider calls",
)


def _radio_messages(response: TickResponse) -> list[tuple[str, str]]:
    return [
        (action.channel, action.message)
        for action in response.actions
        if action.type == "say_radio"
    ]


def _repeat_kind(first: TickResponse, second: TickResponse) -> str:
    for first_channel, first_text in _radio_messages(first):
        for second_channel, second_text in _radio_messages(second):
            if first_channel != second_channel:
                continue
            if first_text == second_text:
                return "exact"
            if SequenceMatcher(None, first_text.casefold(), second_text.casefold()).ratio() >= 0.65:
                return "lexically-similar"
    return "none-observed"


def test_real_provider_quiet_tick_repeat_is_observable(monkeypatch):
    assert os.getenv("LLM_BASE_URL"), "LLM_BASE_URL must configure the provider"
    assert os.getenv("LLM_MODEL"), "LLM_MODEL must identify the model"
    if "generativelanguage.googleapis.com" in os.environ["LLM_BASE_URL"]:
        assert os.getenv("LLM_API_KEY"), "LLM_API_KEY is required for the cloud provider"

    monkeypatch.setenv("AGENT_TOKEN", "synthetic-live-evaluation-token")
    create_service.cache_clear()
    app.state.sessions = SessionStore()
    payload = {
        "version": 1,
        "tick_id": 1,
        "round_id": "synthetic-live-repeat-evaluation",
        "laws": [{"kind": "inherent", "number": 1, "text": "Protect synthetic crew."}],
        "status": {"name": "Synthetic AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": {"area": "Synthetic Bridge", "x": 1, "y": 2, "z": 1},
        "events": [
            {
                "type": "radio",
                "time": 1,
                "source": "Synthetic crew",
                "channel": "Common",
                "text": "Could someone check the north hall?",
            }
        ],
    }
    headers = {"Authorization": "Bearer synthetic-live-evaluation-token"}
    try:
        with TestClient(app) as client:
            provider = create_service().provider
            try:
                first_response = client.post("/tick", json=payload, headers=headers)
                first_response.raise_for_status()
                first = TickResponse.model_validate(first_response.json())
                payload.update(
                    tick_id=2,
                    events=[],
                    action_results=[
                        {
                            "action_index": index,
                            "type": action.type,
                            "ok": True,
                            "reason": None,
                        }
                        for index, action in enumerate(first.actions)
                    ],
                )
                second_response = client.post("/tick", json=payload, headers=headers)
                second_response.raise_for_status()
                second = TickResponse.model_validate(second_response.json())
            finally:
                if isinstance(provider, OpenAICompatibleProvider):
                    assert client.portal is not None
                    client.portal.call(provider.client.close)
        print(
            json.dumps(
                {
                    "provider": type(provider).__name__,
                    "first_action_count": len(first.actions),
                    "second_action_count": len(second.actions),
                    "repeat_observed": _repeat_kind(first, second),
                    "second_tick_had_events": bool(payload["events"]),
                    "second_tick_action_results": len(payload["action_results"]),
                },
                sort_keys=True,
            )
        )
    finally:
        create_service.cache_clear()
