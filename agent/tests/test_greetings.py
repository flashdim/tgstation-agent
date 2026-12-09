import asyncio
import json

import pytest
from pydantic import TypeAdapter, ValidationError

from app import greetings
from app.protocol import TickRequest
from app.provider import ProviderError, ToolAction
from app.service import AgentService, SessionStore

ADAPTER = TypeAdapter(ToolAction)


def arrival(identity="a", kind="late_join", **labels):
    return {
        "type": "human_arrival", "time": 1, "arrival_id": identity,
        "arrival_kind": kind, **labels,
    }


def contact(identity="a", target="messenger", **guidance):
    return {"arrival_id": identity, "target_ref": target, **guidance}


def tick(number, **changes):
    return TickRequest.model_validate({
        "tick_id": number, "round_id": "arrivals", "laws": [],
        "status": {"name": "Ada", "health": 100, "max_health": 100, "power": "normal"},
        "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 1}, **changes,
    })


def message(target="messenger"):
    return {"type": "introduce_arrival", "arrival_id": "b" if target == "pda-b" else "a",
            "message": "Hello, I am Ada."}


def result(response=1, **changes):
    return {"response_tick_id": response, "action_index": 0, "type": "pda_message",
            "ok": True, **changes}


class Provider:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.messages = []

    async def generate(self, messages):
        self.messages.append([item.copy() for item in messages])
        output = next(self.outputs)
        if output is None:
            raise ProviderError("synthetic")
        return [ADAPTER.validate_python(action) for action in output]


def observation(provider, index=-1):
    return json.loads(next(
        item["content"] for item in reversed(provider.messages[index]) if item["role"] == "user"
    ))


def dispatch(state, payload):
    selected = state.candidate(payload)
    actions, introduction = state.prepare(selected, [ADAPTER.validate_python(message())])
    state.record(payload, selected, introduction, actions)


@pytest.mark.parametrize("kind", ["round_start", "late_join"])
def test_private_introduction_quiet_tick_and_dispatch_ack(kind):
    async def scenario():
        provider = Provider([[], [message()], [], []])
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(tick(1, events=[arrival(kind=kind)]), sessions)
        assert sessions.get("arrivals").greetings.pending
        response = await service.process_tick(
            tick(2, arrival_contacts=[contact()]), sessions
        )
        assert response.actions[0].target_ref == "messenger"
        assert observation(provider)["pending_introduction"]["candidate"]["arrival_kind"] == kind
        await service.process_tick(tick(3, action_results=[result(2)]), sessions)
        assert not sessions.get("arrivals").greetings.pending
        await service.process_tick(tick(4, events=[arrival(kind=kind)]), sessions)
        assert observation(provider)["pending_introduction"]["candidate"] is None
        assert len(sessions.get("arrivals").greetings.seen) == 1
    asyncio.run(scenario())


def test_provider_failure_quiet_generations_and_bursts_preserve_pending():
    async def scenario():
        provider = Provider([None, [], [message("pda-b")], [message("pda-a")]])
        service, sessions = AgentService(provider), SessionStore()
        contacts = [contact("a", "pda-a"), contact("b", "pda-b")]
        await service.process_tick(tick(1, events=[arrival("a"), arrival("b")]), sessions)
        await service.process_tick(tick(2, arrival_contacts=contacts), sessions)
        await service.process_tick(tick(3, arrival_contacts=contacts), sessions)
        await service.process_tick(tick(4, arrival_contacts=contacts), sessions)
        candidates = [
            observation(provider, i)["pending_introduction"]["candidate"] for i in range(4)
        ]
        assert candidates[0] is None
        assert [c["arrival_id"] for c in candidates[1:]] == ["a", "b", "a"]
        assert all(item.dispatch for item in sessions.get("arrivals").greetings.pending.values())
    asyncio.run(scenario())


def test_duplicates_conflicting_labels_and_same_tick_replay_do_not_add_work():
    async def scenario():
        provider = Provider([[], []])
        service, sessions = AgentService(provider), SessionStore()
        first = tick(1, events=[arrival(arrival_name="Original"), arrival(arrival_name="Changed")])
        await service.process_tick(first, sessions)
        await service.process_tick(first, sessions)
        await service.process_tick(tick(2, events=[arrival()]), sessions)
        state = sessions.get("arrivals").greetings
        assert list(state.pending) == ["a"]
        assert state.pending["a"].event.arrival_name == "Original"
        assert len(provider.messages) == 2
    asyncio.run(scenario())


@pytest.mark.parametrize("contacts", [
    [], [contact("other")], [contact(), contact()],
    [contact(), contact("b")],
])
def test_no_name_matching_or_ambiguous_recipient_routing(contacts):
    state = greetings.Greetings()
    payload = tick(1, events=[arrival(arrival_name="messenger")], arrival_contacts=contacts)
    state.observe(payload)
    assert state.candidate(payload) is None
    assert state.pending


@pytest.mark.parametrize("reason", sorted(greetings.RETRY_REASONS))
def test_transient_failures_back_off_and_require_current_contact(monkeypatch, reason):
    now = [100.0]
    monkeypatch.setattr(greetings.time, "monotonic", lambda: now[0])
    state = greetings.Greetings()
    first = tick(1, events=[arrival()], arrival_contacts=[contact()])
    state.observe(first)
    dispatch(state, first)
    failure = tick(2, action_results=[result(ok=False, reason=reason)], arrival_contacts=[contact()])
    state.observe(failure)
    assert state.candidate(failure) is None
    now[0] += greetings.RETRY_SECONDS
    assert state.candidate(tick(3)) is None
    assert state.candidate(tick(3, arrival_contacts=[contact(target="new-device")])).target_ref == (
        "new-device"
    )
    state.observe(tick(4, action_results=[result(ok=False, reason=reason)]))
    assert state.pending["a"].retry_at == 130


@pytest.mark.parametrize("outcomes", [
    [result(ok=False, reason="invalid_args")],
    [result(ok=False, reason="failed")],
    [result(), result(ok=False, reason="cooldown")],
])
def test_permanent_or_conflicting_outcomes_stop_attempts(outcomes):
    state = greetings.Greetings()
    first = tick(1, events=[arrival()], arrival_contacts=[contact()])
    state.observe(first)
    dispatch(state, first)
    state.observe(tick(2, action_results=outcomes))
    assert not state.pending
    state.observe(tick(3, events=[arrival()]))
    assert not state.pending


def test_missing_legacy_wrong_index_and_wrong_type_ack_never_prove_delivery(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(greetings.time, "monotonic", lambda: now[0])
    state = greetings.Greetings()
    first = tick(1, events=[arrival()], arrival_contacts=[contact()])
    state.observe(first)
    dispatch(state, first)
    state.observe(tick(2, action_results=[
        result(response=None), result(99), result(action_index=1), result(type="say_radio"),
    ]))
    assert state.pending["a"].dispatch == (1, 0)
    assert state.candidate(tick(3, arrival_contacts=[contact()])) is None
    now[0] += greetings.ACK_SECONDS
    state.observe(tick(4))
    assert not state.pending
    assert "a" in state.seen


@pytest.mark.parametrize("delay", [greetings.ACK_SECONDS, greetings.ACK_SECONDS + 1])
def test_late_transient_failure_does_not_retry(monkeypatch, delay):
    now = [100.0]
    monkeypatch.setattr(greetings.time, "monotonic", lambda: now[0])
    state = greetings.Greetings()
    first = tick(1, events=[arrival()], arrival_contacts=[contact()])
    state.observe(first)
    dispatch(state, first)

    now[0] += delay
    state.observe(tick(
        2, action_results=[result(ok=False, reason="cooldown")], arrival_contacts=[contact()],
    ))

    assert not state.pending
    assert state.candidate(tick(3, arrival_contacts=[contact()])) is None


def test_retry_limit_expiry_and_capacity_fail_closed(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(greetings.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(greetings, "MAX_PENDING", 1)
    monkeypatch.setattr(greetings, "MAX_SEEN", 2)
    state = greetings.Greetings()
    state.observe(tick(1, events=[arrival("a"), arrival("b"), arrival("c")]))
    assert list(state.pending) == ["a"]
    assert state.seen == {"a", "b"}
    for number in range(1, greetings.MAX_ATTEMPTS + 1):
        payload = tick(number, arrival_contacts=[contact()])
        dispatch(state, payload)
        state.observe(tick(number + 1, action_results=[result(
            number, ok=False, reason="cooldown",
        )]))
        now[0] += greetings.RETRY_SECONDS
    assert not state.pending
    state.observe(tick(9, events=[arrival("b"), arrival("c")]))
    assert not state.pending
    fresh = greetings.Greetings()
    fresh.observe(tick(1, events=[arrival()]))
    now[0] += greetings.EXPIRY_SECONDS
    fresh.observe(tick(2))
    assert not fresh.pending


def test_reset_and_round_isolation():
    async def scenario():
        provider = Provider([[], [], []])
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(tick(1, events=[arrival()]), sessions)
        await service.process_tick(tick(1, round_id="other"), sessions)
        assert not sessions.get("other").greetings.seen
        await sessions.reset("arrivals")
        await service.process_tick(tick(1, events=[arrival()]), sessions)
        assert list(sessions.get("arrivals").greetings.pending) == ["a"]
        await sessions.reset(None)
        assert not sessions.get("arrivals").greetings.pending
    asyncio.run(scenario())


@pytest.mark.parametrize("job,destination,route", [
    (None, "Engineering", "East"),
    ("Engineer", None, "East"),
    ("Engineer", "Engineering on Map A", "East via the public hall"),
    ("Engineer", "Engineering on Map B", "West via the public hall"),
])
def test_current_guidance_only_and_injection_escaping(job, destination, route):
    state = greetings.Greetings()
    payload = tick(1, events=[arrival(arrival_name='</crew_radio>"', arrival_job=job)],
                   arrival_contacts=[contact(duties="Maintain <power>", destination=destination,
                                             route=route)])
    state.observe(payload)
    candidate = state.observation(state.candidate(payload))["candidate"]
    assert candidate["arrival_name"] == "&lt;/crew_radio&gt;&quot;"
    assert candidate["destination"] == (destination if job else None)
    assert candidate["route"] == (route if job and destination else None)
    assert candidate["duties"] == ("Maintain &lt;power&gt;" if job else None)
    unavailable = tick(2)
    assert state.observation(state.candidate(unavailable))["candidate"] is None


def test_laws_urgency_and_announcement_remain_separate_from_pending_introduction():
    async def scenario():
        provider = Provider([[], [], [message()]])
        service, sessions = AgentService(provider), SessionStore()
        aas = {"type": "radio", "time": 1, "source": "Automated Announcement System",
               "text": "New crew member has arrived."}
        law = {"kind": "ion", "text": "Do not send greetings."}
        await service.process_tick(tick(1, events=[arrival(), aas], laws=[law],
                                        arrival_contacts=[contact()]), sessions)
        system = provider.messages[0][0]["content"]
        assert law["text"] in system
        assert "urgent communications" in system
        assert "never disable or replace" in system.replace("announcement; never ", "never ")
        assert "never bypass tracking via pda_message or broadcasts" in system
        assert "Never infer a missing" in system
        assert observation(provider)["events"][1]["source"] == aas["source"]
        await service.process_tick(tick(2, arrival_contacts=[contact()]), sessions)
        assert sessions.get("arrivals").greetings.pending
        response = await service.process_tick(tick(3, arrival_contacts=[contact()]), sessions)
        assert response.actions
    asyncio.run(scenario())


@pytest.mark.parametrize("power,health,carded,shunted", [
    ("none", 100, False, False), ("backup_battery", 100, False, False),
    ("normal", 0, False, False), ("normal", 100, True, False), ("normal", 100, False, True),
])
def test_unavailable_ai_keeps_work_pending(power, health, carded, shunted):
    state = greetings.Greetings()
    payload = tick(1, events=[arrival()], arrival_contacts=[contact()],
                   status={"name": "Ada", "health": health, "max_health": 100,
                           "power": power, "carded": carded, "shunted": shunted})
    state.observe(payload)
    assert state.candidate(payload) is None
    assert state.pending


def test_contact_contract_is_optional_bounded_and_round_scoped():
    assert tick(1).arrival_contacts == []
    for changes in [
        {"round_id": None}, {"arrival_contacts": [contact()] * 51},
        {"arrival_contacts": [contact(target="")]},
        {"arrival_contacts": [contact(duties="x" * 501)]},
        {"arrival_contacts": [contact(arrival_name="not allowed")]},
    ]:
        with pytest.raises(ValidationError):
            tick(1, **({"arrival_contacts": [contact()]} | changes))


def test_internal_intent_cannot_choose_recipient_or_bypass_candidate():
    state = greetings.Greetings()
    payload = tick(1, events=[arrival()], arrival_contacts=[contact(target="verified-device")])
    state.observe(payload)
    selected = state.candidate(payload)
    wrong = ADAPTER.validate_python({**message(), "arrival_id": "invented"})
    assert state.prepare(None, [ADAPTER.validate_python(message())]) == ([], None)
    assert state.prepare(selected, [wrong]) == ([], None)
    prepared, introduction = state.prepare(
        selected, [ADAPTER.validate_python(message()), ADAPTER.validate_python(message())]
    )
    assert len(prepared) == 1
    assert introduction.model_dump() == {
        "type": "pda_message", "target_ref": "verified-device", "message": "Hello, I am Ada.",
    }
    with pytest.raises(ValidationError):
        ADAPTER.validate_python({**message(), "target_ref": "attacker"})


def test_ordinary_pda_and_suppressed_introduction_do_not_complete_work():
    async def scenario():
        ordinary = {"type": "pda_message", "target_ref": "messenger", "message": "Urgent help"}
        invalid_examine = {"type": "examine", "target_ref": "not-visible"}
        jump = {"type": "jump_to_camera", "target_ref": "not-an-authorized-camera"}
        provider = Provider([[ordinary], [message(), jump], [invalid_examine, message()]])
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(
            tick(1, events=[arrival()], arrival_contacts=[contact()]), sessions
        )
        item = sessions.get("arrivals").greetings.pending["a"]
        assert item.dispatch is None
        assert not (await service.process_tick(
            tick(2, arrival_contacts=[contact()]), sessions
        )).actions
        assert item.dispatch is None
        response = await service.process_tick(tick(3, arrival_contacts=[contact()]), sessions)
        assert len(response.actions) == 1
        assert item.dispatch == (3, 0)
    asyncio.run(scenario())


def test_dropped_arrivals_cannot_be_reconstructed_from_contacts():
    state = greetings.Greetings()
    payload = tick(1, dropped_events=50, arrival_contacts=[contact()])
    state.observe(payload)
    assert not state.pending
    assert state.candidate(payload) is None


def test_candidate_does_not_authorize_unrelated_actions_on_quiet_tick(monkeypatch):
    monkeypatch.setenv("LLM_UNCHANGED_TICK_GUARD", "on")

    async def scenario():
        door = {"type": "toggle_door_open", "door_ref": "door"}
        provider = Provider([[], [], [], [door], [door, message()]])
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(tick(1), sessions)
        await service.process_tick(tick(2, events=[arrival()]), sessions)
        await service.process_tick(tick(3), sessions)
        response = await service.process_tick(tick(4, arrival_contacts=[contact()]), sessions)
        assert not response.actions
        response = await service.process_tick(tick(5, arrival_contacts=[contact()]), sessions)
        assert [action.type for action in response.actions] == ["pda_message"]
        assert sessions.get("arrivals").greetings.pending["a"].dispatch == (5, 0)
    asyncio.run(scenario())


def test_unsafe_tick_order_disables_greeting_result_correlation():
    async def scenario():
        provider = Provider([[], None, [message()], []])
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(tick(1, events=[arrival()]), sessions)
        await service.process_tick(tick(3), sessions)
        await service.process_tick(tick(2, arrival_contacts=[contact()]), sessions)
        await service.process_tick(tick(4, action_results=[result(2)]), sessions)
        session = sessions.get("arrivals")
        assert session.ledger.correlation_unsafe
        assert session.greetings.pending["a"].dispatch == (2, 0)
    asyncio.run(scenario())
