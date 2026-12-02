import asyncio
import json
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.protocol import TickRequest
from app.service import AgentService, SessionStore

TOKEN = "test-agent-token"
TICK = {
    "version": 1,
    "tick_id": 1,
    "round_id": "round-a",
    "laws": [{"kind": "inherent", "number": 1, "text": "Protect humans."}],
    "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
    "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 3},
    "events": [{"type": "radio", "time": 1, "source": "Crew", "text": "Hello"}],
}


class FakeProvider:
    def __init__(self):
        self.calls = []

    async def generate(self, messages):
        self.calls.append(deepcopy(messages))
        return []


@pytest.fixture
def client(monkeypatch):
    provider = FakeProvider()
    monkeypatch.setenv("AGENT_TOKEN", TOKEN)
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setattr("app.main.create_service", lambda: AgentService(provider))
    app.state.sessions = SessionStore()
    with TestClient(app) as test_client:
        yield test_client, provider


def test_health_is_public(client):
    response = client[0].get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    ("headers", "expected_status"),
    [
        ({}, 401),
        ({"Authorization": "Bearer wrong"}, 401),
        ({"Authorization": "Basic test-agent-token"}, 401),
    ],
)
def test_tick_requires_valid_bearer_token(client, headers, expected_status):
    response = client[0].post("/tick", json=TICK, headers=headers)
    assert response.status_code == expected_status


def test_unconfigured_auth_fails_closed(client, monkeypatch):
    monkeypatch.delenv("AGENT_TOKEN")
    response = client[0].post("/reset", json={"version": 1})
    assert response.status_code == 503


def test_tick_returns_valid_empty_response_and_preserves_round_context(client):
    test_client, provider = client
    headers = {"Authorization": f"Bearer {TOKEN}"}

    first = test_client.post("/tick", json=TICK, headers=headers)
    second_payload = {**TICK, "tick_id": 2}
    second = test_client.post("/tick", json=second_payload, headers=headers)

    assert first.status_code == 200
    assert first.json() == {"version": 1, "tick_id": 1, "actions": []}
    assert second.status_code == 200
    assert len(provider.calls) == 2
    assert provider.calls[0][0]["role"] == "system"
    assert provider.calls[1][1]["role"] == "user"
    assert provider.calls[1][2]["role"] == "assistant"
    assert provider.calls[1][-1]["role"] == "user"
    assert '"Hello"' in provider.calls[1][-1]["content"]


def test_round_context_is_isolated(client):
    test_client, provider = client
    headers = {"Authorization": f"Bearer {TOKEN}"}
    test_client.post("/tick", json=TICK, headers=headers)
    other_round = {**TICK, "round_id": "round-b"}

    test_client.post("/tick", json=other_round, headers=headers)

    assert len(provider.calls[1]) == 2
    assert provider.calls[1][0]["role"] == "system"
    assert provider.calls[1][1]["role"] == "user"


def test_reset_clears_only_the_requested_round(client):
    test_client, provider = client
    headers = {"Authorization": f"Bearer {TOKEN}"}
    test_client.post("/tick", json=TICK, headers=headers)
    test_client.post("/tick", json={**TICK, "round_id": "round-b"}, headers=headers)

    response = test_client.post(
        "/reset", json={"version": 1, "round_id": "round-a"}, headers=headers
    )
    test_client.post("/tick", json={**TICK, "tick_id": 2}, headers=headers)
    test_client.post("/tick", json={**TICK, "round_id": "round-b", "tick_id": 2}, headers=headers)

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert len(provider.calls[2]) == 2
    assert len(provider.calls[3]) == 4


def test_reset_without_round_id_clears_all_sessions(client):
    test_client, provider = client
    headers = {"Authorization": f"Bearer {TOKEN}"}
    test_client.post("/tick", json=TICK, headers=headers)
    test_client.post("/tick", json={**TICK, "round_id": "round-b"}, headers=headers)

    response = test_client.post("/reset", json={"version": 1}, headers=headers)
    test_client.post("/tick", json=TICK, headers=headers)

    assert response.status_code == 200
    assert len(provider.calls[-1]) == 2


def test_tick_waiting_during_reset_uses_the_new_session():
    async def exercise():
        sessions = SessionStore()
        old_session = sessions.get("round-a")
        await old_session.lock.acquire()
        reset_task = asyncio.create_task(sessions.reset("round-a"))
        await asyncio.sleep(0)

        provider = FakeProvider()
        service = AgentService(provider)
        tick_task = asyncio.create_task(
            service.process_tick(TickRequest.model_validate(TICK), sessions)
        )
        await asyncio.sleep(0)
        old_session.lock.release()
        await asyncio.gather(reset_task, tick_task)

        assert sessions.get("round-a") is not old_session
        assert len(provider.calls) == 1
        assert len(provider.calls[0]) == 2

    asyncio.run(exercise())


def test_tick_rejects_invalid_protocol_payload(client):
    response = client[0].post(
        "/tick",
        json={**TICK, "version": 9},
        headers={"Authorization": f"Bearer {TOKEN}"},
    )
    assert response.status_code == 422


def test_tick_rejects_request_body_over_limit(client):
    large = json.dumps({**TICK, "events": [], "round_id": "x" * (65 * 1024)})
    response = client[0].post(
        "/tick",
        content=large,
        headers={
            "Authorization": f"Bearer {TOKEN}",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 413


def test_tick_returns_no_actions_and_logs_provider_errors(client, monkeypatch):
    test_client, _ = client

    class BrokenProvider:
        async def generate(self, messages):
            from app.provider import ProviderError

            raise ProviderError("provider unavailable")

    monkeypatch.setattr("app.main.create_service", lambda: AgentService(BrokenProvider()))
    response = test_client.post(
        "/tick",
        json=TICK,
        headers={"Authorization": f"Bearer {TOKEN}"},
    )

    assert response.status_code == 200
    assert response.json() == {"version": 1, "tick_id": 1, "actions": []}
