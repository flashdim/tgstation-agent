import pytest
from pydantic import TypeAdapter, ValidationError

from app.export_schema import OUT, render
from app.protocol import MAX_ACTIONS, Action, TickRequest, TickResponse

REQ = {
    "version": 1,
    "tick_id": 1,
    "laws": [{"kind": "inherent", "number": 1, "text": "Protect humans."}],
    "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
    "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 3},
    "events": [{"type": "radio", "time": 12.5, "source": "Bob", "channel": "Common", "text": "hi"}],
}


def test_request_roundtrip():
    assert TickRequest.model_validate(REQ).events[0].channel == "Common"


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "extra": 1})


def test_wrong_version_rejected():
    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "version": 2})


def test_action_discriminator_and_args():
    a = TypeAdapter(Action)
    assert a.validate_python({"type": "set_door_electrified", "door_ref": "[0x1]", "state": True})
    with pytest.raises(ValidationError):
        a.validate_python({"type": "delete_station"})
    with pytest.raises(ValidationError):
        a.validate_python({"type": "say_radio", "channel": "Common"})


def test_action_cap():
    acts = [{"type": "track_mob", "mob_ref": "[0x1]"}] * (MAX_ACTIONS + 1)
    with pytest.raises(ValidationError):
        TickResponse.model_validate({"version": 1, "tick_id": 1, "actions": acts})


def test_committed_schemas_are_current():
    for fname, text in render().items():
        assert (OUT / fname).read_text() == text, "run: python -m app.export_schema"
