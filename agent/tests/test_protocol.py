from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from app.export_schema import OUT, render
from app.protocol import (
    MAX_ACTIONS,
    MAX_EXAMINE_TEXT,
    MAX_STATION_NAME,
    Action,
    TickRequest,
    TickResponse,
)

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


def test_speech_event_id_is_optional_and_bounded():
    for event_type in ("speech", "radio"):
        event = {"type": event_type, "time": 1, "text": "Hello"}
        assert TickRequest.model_validate({**REQ, "events": [event]}).events[0].event_id is None
        assert (
            TickRequest.model_validate(
                {**REQ, "events": [{**event, "event_id": "utterance_7-A"}]}
            )
            .events[0]
            .event_id
            == "utterance_7-A"
        )
        for event_id in ("", "contains space", "<tag>", "x" * 65):
            with pytest.raises(ValidationError):
                TickRequest.model_validate(
                    {**REQ, "events": [{**event, "event_id": event_id}]}
                )


def test_event_id_is_rejected_for_non_speech_events():
    event = {"type": "alert", "time": 1, "text": "Hello", "event_id": "utterance_1"}
    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "events": [event]})


def test_human_arrival_event_requires_round_scoped_identity():
    arrival = {
        "type": "human_arrival",
        "time": 12.5,
        "arrival_id": "arrival_1",
        "arrival_kind": "late_join",
        "arrival_name": "Ada",
        "arrival_job": "Engineer",
    }

    request = TickRequest.model_validate(
        {**REQ, "round_id": "round-a", "events": [arrival, arrival]}
    )

    assert request.events[0].arrival_id == request.events[1].arrival_id
    assert request.events[0].arrival_kind == "late_join"


@pytest.mark.parametrize(
    "arrival",
    [
        {"type": "human_arrival", "time": 1, "arrival_kind": "late_join"},
        {"type": "human_arrival", "time": 1, "arrival_id": "arrival_1"},
        {
            "type": "human_arrival",
            "time": 1,
            "arrival_id": "arrival_1",
            "arrival_kind": "respawn",
        },
        {
            "type": "human_arrival",
            "time": 1,
            "arrival_id": "arrival_1",
            "arrival_kind": "late_join",
            "source": "Account",
        },
        {
            "type": "human_arrival",
            "time": 1,
            "arrival_id": "arrival_1",
            "arrival_kind": "late_join",
            "text": "extra event text",
        },
        {
            "type": "human_arrival",
            "time": 1,
            "arrival_id": "arrival_1",
            "arrival_kind": "late_join",
            "arrival_name": " ",
        },
        {
            "type": "human_arrival",
            "time": 1,
            "arrival_id": "arrival!1",
            "arrival_kind": "late_join",
        },
        {
            "type": "human_arrival",
            "time": 1,
            "arrival_id": "a" * 65,
            "arrival_kind": "late_join",
        },
        {
            "type": "human_arrival",
            "time": 1,
            "arrival_id": "arrival_1",
            "arrival_kind": "late_join",
            "arrival_name": "A" * 81,
        },
    ],
)
def test_invalid_human_arrival_event_is_rejected(arrival):
    with pytest.raises(ValidationError):
        TickRequest.model_validate(
            {**REQ, "round_id": "round-a", "events": [arrival]}
        )


def test_human_arrival_requires_round_id():
    arrival = {
        "type": "human_arrival",
        "time": 1,
        "arrival_id": "arrival_1",
        "arrival_kind": "round_start",
    }

    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "events": [arrival]})
    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "round_id": " ", "events": [arrival]})


def test_arrival_fields_are_rejected_on_other_event_types():
    event = {
        "type": "radio",
        "time": 1,
        "source": "Crew",
        "text": "Hello",
        "arrival_id": "arrival_1",
    }

    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "events": [event]})


def test_unknown_event_type_is_rejected():
    event = {"type": "unknown_arrival_type", "time": 1}

    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "events": [event]})


def test_pre_arrival_v1_receiver_rejects_new_event():
    class LegacyEvent(BaseModel):
        model_config = ConfigDict(extra="forbid")
        type: Literal["radio", "speech", "alert", "law_change", "action_result", "system"]
        time: float
        source: str | None = None
        job: str | None = None
        channel: str | None = None
        ref: str | None = None
        text: str = ""

    assert LegacyEvent.model_validate(REQ["events"][0]).type == "radio"
    arrival = {
        "type": "human_arrival",
        "time": 1,
        "arrival_id": "arrival_1",
        "arrival_kind": "round_start",
    }
    assert TickRequest.model_validate({**REQ, "round_id": "r1", "events": [arrival]})
    with pytest.raises(ValidationError):
        LegacyEvent.model_validate(arrival)


def test_arrival_conditional_requirements_are_exported_in_schema():
    schema = TickRequest.model_json_schema()
    event_schema = schema["$defs"]["Event"]
    event_condition = event_schema["allOf"][0]
    speech_condition = event_schema["allOf"][1]
    tick_condition = schema["allOf"][0]

    assert event_condition["then"]["required"] == ["arrival_id", "arrival_kind"]
    assert event_condition["then"]["properties"]["text"] == {"const": ""}
    assert tick_condition["then"]["required"] == ["round_id"]
    assert speech_condition["if"]["properties"]["type"]["enum"] == ["radio", "speech"]
    assert speech_condition["else"]["properties"]["event_id"] == {"type": "null"}
    event_id_schema = event_schema["properties"]["event_id"]["anyOf"][0]
    assert event_id_schema["maxLength"] == 64
    assert event_id_schema["pattern"] == "^[A-Za-z0-9_-]+$"


@pytest.mark.parametrize("name", [None, "", "Station", "🚀" * MAX_STATION_NAME])
def test_optional_station_name_accepts_bounded_values(name):
    assert TickRequest.model_validate({**REQ, "station_name": name}).station_name == name


def test_station_name_is_optional_for_existing_clients():
    assert TickRequest.model_validate(REQ).station_name is None


@pytest.mark.parametrize("name", ["🚀" * (MAX_STATION_NAME + 1), 123, ["Station"]])
def test_station_name_rejects_invalid_values(name):
    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "station_name": name})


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


def test_examine_action_requires_snapshot_reference_argument():
    adapter = TypeAdapter(Action)
    assert adapter.validate_python({"type": "examine", "target_ref": "[0x1]"}).target_ref == "[0x1]"
    for action in (
        {"type": "examine"},
        {"type": "examine", "target_ref": ""},
        {"type": "examine", "target_ref": "x" * 65},
        {"type": "examine", "target_ref": "ref", "extra": True},
    ):
        with pytest.raises(ValidationError):
            adapter.validate_python(action)


def test_state_laws_action_has_no_arguments():
    response = TickResponse.model_validate(
        {"version": 1, "tick_id": 1, "actions": [{"type": "state_laws"}]}
    )
    assert response.model_dump()["actions"] == [{"type": "state_laws"}]
    with pytest.raises(ValidationError):
        TypeAdapter(Action).validate_python({"type": "state_laws", "message": "fake laws"})


def test_action_cap():
    acts = [{"type": "track_mob", "mob_ref": "[0x1]"}] * (MAX_ACTIONS + 1)
    with pytest.raises(ValidationError):
        TickResponse.model_validate({"version": 1, "tick_id": 1, "actions": acts})


@pytest.mark.parametrize(
    "reason",
    [
        "unknown_type",
        "invalid_args",
        "invalid_channel",
        "invalid_ref",
        "not_visible",
        "dead",
        "cooldown",
        "rate_limited",
        "disabled",
        "network_unavailable",
        "failed",
    ],
)
def test_action_result_accepts_documented_reason(reason):
    result = {"action_index": 0, "type": "track_mob", "ok": False, "reason": reason}
    assert (
        TickRequest.model_validate({**REQ, "action_results": [result]}).action_results[0].reason
        == reason
    )


def test_examine_result_is_optional_bounded_and_examine_only():
    result = {"action_index": 0, "type": "examine", "ok": True}
    assert TickRequest.model_validate({**REQ, "action_results": [result]}).action_results[
        0
    ].examine_text is None
    text = "x" * MAX_EXAMINE_TEXT
    parsed = TickRequest.model_validate(
        {**REQ, "action_results": [{**result, "examine_text": text}]}
    )
    assert parsed.action_results[0].examine_text == text
    with pytest.raises(ValidationError):
        TickRequest.model_validate(
            {**REQ, "action_results": [{**result, "examine_text": text + "x"}]}
        )
    with pytest.raises(ValidationError):
        TickRequest.model_validate(
            {
                **REQ,
                "action_results": [
                    {"action_index": 0, "type": "track_mob", "ok": True, "examine_text": "text"}
                ],
            }
        )
    with pytest.raises(ValidationError):
        TickRequest.model_validate(
            {
                **REQ,
                "action_results": [
                    {"action_index": 0, "type": "examine", "ok": False, "examine_text": "text"}
                ],
            }
        )


def test_examine_result_constraints_are_exported_in_schema():
    schema = TickRequest.model_json_schema()["$defs"]["ActionResult"]
    condition = schema["allOf"][0]

    assert condition["if"]["required"] == ["examine_text"]
    assert condition["then"]["properties"]["type"] == {"const": "examine"}
    assert condition["then"]["properties"]["ok"] == {"const": True}
    assert schema["properties"]["examine_text"]["anyOf"][0]["maxLength"] == MAX_EXAMINE_TEXT


def test_action_result_response_tick_id_is_optional_and_positive():
    result = {"action_index": 0, "type": "track_mob", "ok": True}
    for value in (None, 42):
        parsed = TickRequest.model_validate(
            {**REQ, "action_results": [{**result, "response_tick_id": value}]}
        )
        assert parsed.action_results[0].response_tick_id == value
    assert TickRequest.model_validate({**REQ, "action_results": [result]}).action_results[
        0
    ].response_tick_id is None
    with pytest.raises(ValidationError):
        TickRequest.model_validate(
            {**REQ, "action_results": [{**result, "response_tick_id": 0}]}
        )


def test_action_result_accepts_null_or_omitted_reason_and_rejects_unknown():
    result = {"action_index": 0, "type": "track_mob", "ok": True}
    for success in (result, {**result, "reason": None}):
        assert (
            TickRequest.model_validate({**REQ, "action_results": [success]})
            .action_results[0]
            .reason
            is None
        )
    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "action_results": [{**result, "reason": "typo"}]})


def test_action_result_schema_lists_only_documented_reasons():
    schema = TickRequest.model_json_schema()
    reason_schema = schema["$defs"]["ActionResult"]["properties"]["reason"]["anyOf"][0]

    assert reason_schema["enum"] == [
        "unknown_type",
        "invalid_args",
        "invalid_channel",
        "invalid_ref",
        "not_visible",
        "dead",
        "cooldown",
        "rate_limited",
        "disabled",
        "network_unavailable",
        "failed",
    ]


def test_committed_schemas_are_current():
    for fname, text in render().items():
        assert (OUT / fname).read_text() == text, "run: python -m app.export_schema"


CREW = {"ref": "r1", "kind": "crew", "name": "Unknown", "x": 1, "y": 2}


def _entity(**extra):
    return TickRequest.model_validate({**REQ, "snapshot": {"entities": [{**CREW, **extra}]}})


def test_crew_appearance_and_held_are_optional_and_explicit_about_empty_hands():
    legacy = _entity().snapshot.entities[0]
    assert legacy.appearance is None and legacy.held is None
    entity = _entity(
        appearance={
            "visible_name": "Unknown",
            "face_obscured": True,
            "worn": [{"slot": "mask", "item": "gas mask"}, {"slot": "pocket", "item": "pen"},
                     {"slot": "pocket", "item": "id"}],
        },
        held=[{"hand": "left", "item": "toolbox"}, {"hand": "right", "item": None}],
    ).snapshot.entities[0]
    assert entity.appearance.face_obscured is True
    assert entity.held[1].item is None


def test_held_hand_requires_item():
    with pytest.raises(ValidationError) as exc_info:
        _entity(held=[{"hand": "left"}])
    assert exc_info.value.errors()[0]["type"] == "missing"


@pytest.mark.parametrize(
    "extra",
    [
        {"held": [{"hand": "left", "item": "a"}, {"hand": "left", "item": None}]},
        {"held": [{"hand": "left", "item": None}, {"hand": "right", "item": None},
                  {"hand": "left", "item": None}]},
        {"held": [{"hand": "left", "item": "x" * 81}]},
        {"held": [{"hand": "left", "item": "  "}]},
        {"held": [{"hand": "middle", "item": "a"}]},
        {"appearance": {"visible_name": "x" * 81}},
        {"appearance": {"worn": [{"slot": "head", "item": "a"}, {"slot": "head", "item": "b"}]}},
        {"appearance": {"worn": [{"slot": "tail", "item": "a"}]}},
        {"appearance": {"worn": [{"slot": "other", "item": "a"}] * 17}},
        {"appearance": {"extra": 1}},
        {"kind": "airlock", "held": []},
        {"kind": "alarm", "appearance": {}},
    ],
)
def test_invalid_crew_appearance_or_held_is_rejected(extra):
    with pytest.raises(ValidationError):
        _entity(**extra)
