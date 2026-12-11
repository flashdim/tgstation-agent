import asyncio

import pytest
from pydantic import TypeAdapter

from app.protocol import Action, TickRequest
from app.provider import ProviderError
from app.service import AgentService, SessionStore

RADIO = {"type": "say_radio", "channel": "Common", "message": "A new message"}
DOOR = {"type": "toggle_door_open", "door_ref": "door"}
ADAPTER = TypeAdapter(Action)


def tick(number, **changes):
    return TickRequest.model_validate({
        "tick_id": number,
        "round_id": "quiet-test",
        "laws": [],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 1},
        **changes,
    })


@pytest.fixture(autouse=True)
def unchanged_tick_guard_enabled(monkeypatch):
    monkeypatch.setenv("LLM_UNCHANGED_TICK_GUARD", "on")
    # This module tests post-generation action filtering, which requires model proposals.
    monkeypatch.setattr("app.service.TickDiff.should_skip", lambda *args, **kwargs: False)


class Provider:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = 0

    async def generate(self, messages):
        self.calls += 1
        output = next(self.outputs)
        if output is None:
            raise ProviderError("synthetic failure")
        return [ADAPTER.validate_python(action) for action in output]


async def run(ticks, outputs):
    provider = Provider(outputs)
    service, sessions = AgentService(provider), SessionStore()
    responses = [await service.process_tick(item, sessions) for item in ticks]
    return provider, responses


@pytest.mark.parametrize("proposal", [
    RADIO,
    {"type": "state_laws"},
    {"type": "ai_announcement", "message": "An announcement"},
    {"type": "pda_message", "target_ref": "crew", "message": "A message"},
    DOOR,
])
def test_new_action_on_unchanged_tick_is_suppressed(proposal):
    provider, responses = asyncio.run(run([tick(1), tick(2), tick(3)], [[], [proposal], [proposal]]))
    assert provider.calls == 3
    assert all(not response.actions for response in responses)


def test_new_action_on_unchanged_tick_is_allowed_by_default(monkeypatch):
    monkeypatch.delenv("LLM_UNCHANGED_TICK_GUARD")
    _, responses = asyncio.run(run([tick(1), tick(2)], [[], [DOOR]]))
    assert responses[1].actions[0].model_dump() == DOOR


def test_successful_communication_does_not_authorize_new_action_or_replayed_result():
    result = {"action_index": 0, "type": "say_radio", "ok": True, "response_tick_id": 1}
    _, responses = asyncio.run(run(
        [tick(1), tick(2, action_results=[result]), tick(3, action_results=[result])],
        [[RADIO], [DOOR], [DOOR]],
    ))
    assert [len(response.actions) for response in responses] == [1, 0, 0]


@pytest.mark.parametrize("change", [
    {"events": [{"type": "radio", "time": 1, "text": "Please help"}]},
    {"dropped_events": 1},
    {"laws": [{"kind": "ion", "text": "New law"}]},
    {"status": {"name": "AI", "health": 50, "max_health": 100, "power": "normal"}},
    {"camera": {"area": "Hall", "x": 1, "y": 2, "z": 1}},
    {"station_name": "New station"},
    {"snapshot": {"entities": [{"ref": "fire", "kind": "alarm", "name": "fire",
                                "x": 1, "y": 2, "state": ["fire"]}]}},
])
def test_new_context_allows_action_and_then_returns_to_quiet(change):
    _, responses = asyncio.run(run(
        [tick(1), tick(2, **change), tick(3, **change_without_events(change))],
        [[], [RADIO], [DOOR]],
    ))
    assert [len(response.actions) for response in responses] == [0, 1, 0]


def change_without_events(change):
    return {key: value for key, value in change.items() if key not in {"events", "dropped_events"}}


@pytest.mark.parametrize("first_output", [[], None])
def test_unanswered_event_allows_one_deferred_attempt(first_output):
    event = {"type": "radio", "time": 1, "text": "Please help"}
    _, responses = asyncio.run(run(
        [tick(1), tick(2, events=[event]), tick(3), tick(4)],
        [[], first_output, [RADIO], [DOOR]],
    ))
    assert [len(response.actions) for response in responses] == [0, 0, 1, 0]


def test_deferred_opportunity_expires_after_empty_generation():
    event = {"type": "alert", "time": 1, "text": "Alert"}
    _, responses = asyncio.run(run(
        [tick(1), tick(2, events=[event]), tick(3), tick(4)],
        [[], [], [], [RADIO]],
    ))
    assert all(not response.actions for response in responses)


def test_provider_failure_does_not_consume_deferred_opportunity():
    event = {"type": "radio", "time": 1, "text": "Please help"}
    _, responses = asyncio.run(run(
        [tick(1, events=[event]), tick(2), tick(3), tick(4)],
        [[], None, [RADIO], [DOOR]],
    ))
    assert [len(response.actions) for response in responses] == [0, 0, 1, 0]


def test_replay_does_not_consume_deferred_opportunity():
    event_tick = tick(1, events=[{"type": "radio", "time": 1, "text": "Please help"}])
    provider, responses = asyncio.run(run([event_tick, event_tick, tick(2)], [[], [RADIO]]))
    assert provider.calls == 2
    assert [len(response.actions) for response in responses] == [0, 0, 1]


@pytest.mark.parametrize(("initial", "result"), [
    (RADIO, {"action_index": 0, "type": "say_radio", "ok": False, "reason": "cooldown",
             "response_tick_id": 1}),
    (DOOR, {"action_index": 0, "type": "toggle_door_open", "ok": True, "response_tick_id": 1}),
])
def test_correlated_action_result_allows_followup_once(initial, result):
    _, responses = asyncio.run(run(
        [tick(1), tick(2, action_results=[result]), tick(3, action_results=[result])],
        [[initial], [RADIO], [DOOR]],
    ))
    assert [len(response.actions) for response in responses] == [1, 1, 0]


def test_uncorrelated_result_does_not_authorize_action():
    result = {"action_index": 0, "type": "toggle_door_open", "ok": True, "response_tick_id": 99}
    _, responses = asyncio.run(run([tick(1), tick(2, action_results=[result])], [[DOOR], [RADIO]]))
    assert not responses[1].actions


def test_correlated_delayed_failure_allows_followup():
    result = {"action_index": 0, "type": "say_radio", "ok": False, "reason": "cooldown",
              "response_tick_id": 1}
    _, responses = asyncio.run(run(
        [tick(1), tick(2), tick(3, action_results=[result])],
        [[RADIO], [], [DOOR]],
    ))
    assert [len(response.actions) for response in responses] == [1, 0, 1]


def test_guard_can_be_disabled_independently(monkeypatch):
    monkeypatch.setenv("LLM_UNCHANGED_TICK_GUARD", "off")
    _, responses = asyncio.run(run([tick(1), tick(2)], [[], [RADIO]]))
    assert responses[1].actions[0].model_dump() == RADIO
