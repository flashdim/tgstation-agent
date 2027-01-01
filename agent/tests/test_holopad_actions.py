import asyncio

from pydantic import TypeAdapter, ValidationError

from app.protocol import Action, Event, TickRequest
from app.service import AgentService, SessionStore

ADAPTER = TypeAdapter(Action)
EVENT_ADAPTER = TypeAdapter(Event)

CAMERA = {"area": "AI Chamber", "x": 1, "y": 2, "z": 1}


def tick(number, **changes):
    return TickRequest.model_validate({
        "tick_id": number,
        "round_id": "holopad-test",
        "laws": [],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": CAMERA,
        **changes,
    })


class Provider:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    async def generate(self, messages):
        return [ADAPTER.validate_python(action) for action in next(self.outputs)]


def test_holopad_actions_validate():
    assert ADAPTER.validate_python({"type": "speak_via_holopad", "message": "hello"}).message == "hello"
    assert ADAPTER.validate_python({"type": "hangup_holopad", "target_ref": "[0x5678]"}).target_ref == "[0x5678]"
    assert ADAPTER.validate_python({"type": "project_on_holopad", "target_ref": "[0x9abc]"}).target_ref == "[0x9abc]"
    assert ADAPTER.validate_python({"type": "project_off_holopad", "target_ref": "[0xdef0]"}).target_ref == "[0xdef0]"


def test_call_holopad_is_removed():
    # call_holopad shipped in the initial #76 wave and was removed: it only toggled a
    # projection game-side (never dialed) and duplicated project_on_holopad.
    try:
        ADAPTER.validate_python({"type": "call_holopad", "target_ref": "[0x1234]"})
    except ValidationError:
        pass
    else:
        raise AssertionError("call_holopad should be rejected after removal")


def test_holopad_call_event_validates():
    event = EVENT_ADAPTER.validate_python({
        "type": "holopad_call",
        "time": 123.45,
        "source": "John Doe",
        "job": "Captain",
        "text": "Calling from Bridge holopad",
        "ref": "[0x5678]"
    })
    assert event.type == "holopad_call"
    assert event.source == "John Doe"
    assert event.job == "Captain"
    assert "Bridge holopad" in event.text
    assert event.ref == "[0x5678]"


def test_holopad_presence_request_event_validates():
    event = EVENT_ADAPTER.validate_python({
        "type": "holopad_presence_request",
        "time": 123.45,
        "source": "John Doe",
        "job": "Captain",
        "text": "John Doe requests your presence at the Morgue.",
        "ref": "[0x5678]"
    })
    assert event.type == "holopad_presence_request"
    assert event.source == "John Doe"
    assert event.ref == "[0x5678]"
    assert "Morgue" in event.text


def test_holopad_presence_request_event_rejects_speaker_ref_and_event_id():
    try:
        EVENT_ADAPTER.validate_python({
            "type": "holopad_presence_request",
            "time": 123.45,
            "speaker_ref": "[0x9999]"
        })
        raise AssertionError("speaker_ref should be rejected on holopad_presence_request")
    except ValueError:
        pass
    try:
        EVENT_ADAPTER.validate_python({
            "type": "holopad_presence_request",
            "time": 123.45,
            "event_id": "evt-1"
        })
        raise AssertionError("event_id should be rejected on holopad_presence_request")
    except ValueError:
        pass


def test_holopad_call_event_rejects_speaker_ref_and_event_id():
    try:
        EVENT_ADAPTER.validate_python({
            "type": "holopad_call",
            "time": 123.45,
            "speaker_ref": "[0x1234]"
        })
    except ValidationError as e:
        assert "speaker_ref is only valid for crew communication events" in str(e)
    else:
        raise AssertionError("speaker_ref should be rejected on holopad_call")

    try:
        EVENT_ADAPTER.validate_python({
            "type": "holopad_call",
            "time": 123.45,
            "event_id": "evt_123"
        })
    except ValidationError as e:
        assert "event_id is only valid for crew speech or radio events" in str(e)
    else:
        raise AssertionError("event_id should be rejected on holopad_call")


def test_holopad_actions_require_snapshot_ref():
    async def exercise():
        provider = Provider([
            [{"type": "project_on_holopad", "target_ref": "[0x1111]"}],
            [{"type": "project_on_holopad", "target_ref": "stale-pad"}],
            [{"type": "hangup_holopad", "target_ref": "never-existed"}],
        ])
        service = AgentService(provider)
        sessions = SessionStore()

        # Tick with holopad in snapshot
        response1 = await service.process_tick(
            tick(1, snapshot={
                "entities": [
                    {"ref": "[0x1111]", "kind": "holopad", "name": "Holopad 1", "x": 1, "y": 2}
                ]
            }),
            sessions
        )
        assert len(response1.actions) == 1
        assert response1.actions[0].type == "project_on_holopad"

        # Tick without matching snapshot ref
        response2 = await service.process_tick(
            tick(2, snapshot={
                "entities": [
                    {"ref": "different-pad", "kind": "holopad", "name": "Holopad 2", "x": 3, "y": 4}
                ]
            }),
            sessions
        )
        assert len(response2.actions) == 0

        # Tick without any snapshot
        response3 = await service.process_tick(tick(3), sessions)
        assert len(response3.actions) == 0

    asyncio.run(exercise())
