from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from app.export_schema import OUT, render
from app.protocol import (
    MAX_ACTIONS,
    MAX_EXAMINE_TEXT,
    MAX_PERSONALITY_PRESET_ID,
    MAX_PERSONALITY_PRESETS,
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


def test_speaker_ref_is_optional_and_only_valid_for_crew_messages():
    event = {"type": "radio", "time": 1, "text": "Hello", "speaker_ref": "[0x1234]"}
    assert TickRequest.model_validate({**REQ, "events": [event]}).events[0].speaker_ref == "[0x1234]"
    for speaker_ref in ("", "x" * 65):
        with pytest.raises(ValidationError):
            TickRequest.model_validate({**REQ, "events": [{**event, "speaker_ref": speaker_ref}]})
    invalid = {"type": "alert", "time": 1, "text": "Hello", "speaker_ref": "[0x1234]"}
    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "events": [invalid]})


def test_event_id_is_rejected_for_non_speech_events():
    event = {"type": "alert", "time": 1, "text": "Hello", "event_id": "utterance_1"}
    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "events": [event]})


def test_pda_event_requires_private_reply_target_ref():
    event = {"type": "pda", "time": 1, "source": "Crew", "text": "Hello"}

    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "events": [event]})

    request = TickRequest.model_validate(
        {**REQ, "events": [{**event, "ref": "[0x1234]"}]}
    )
    assert request.events[0].ref == "[0x1234]"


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
        speaker_ref: str | None = None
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
    pda = {"type": "pda", "time": 1, "ref": "[0x1234]"}
    assert TickRequest.model_validate({**REQ, "events": [pda]})
    with pytest.raises(ValidationError):
        LegacyEvent.model_validate(pda)


def test_arrival_conditional_requirements_are_exported_in_schema():
    schema = TickRequest.model_json_schema()
    event_schema = schema["$defs"]["Event"]
    event_condition = event_schema["allOf"][0]
    speech_condition = event_schema["allOf"][1]
    pda_condition = event_schema["allOf"][2]
    tick_condition = schema["allOf"][0]

    assert event_condition["then"]["required"] == ["arrival_id", "arrival_kind"]
    assert event_condition["then"]["properties"]["text"] == {"const": ""}
    assert tick_condition["then"]["required"] == ["round_id"]
    assert speech_condition["if"]["properties"]["type"]["enum"] == ["radio", "speech"]
    assert speech_condition["else"]["properties"]["event_id"] == {"type": "null"}
    assert pda_condition["then"]["required"] == ["ref"]
    assert pda_condition["then"]["properties"]["ref"] == {"type": "string"}
    assert event_schema["properties"]["speaker_ref"]["anyOf"][0]["maxLength"] == 64
    event_id_schema = event_schema["properties"]["event_id"]["anyOf"][0]
    assert event_id_schema["maxLength"] == 64
    assert event_id_schema["pattern"] == "^[A-Za-z0-9_-]+$"


@pytest.mark.parametrize("name", [None, "", "Station", "🚀" * MAX_STATION_NAME])
def test_optional_station_name_accepts_bounded_values(name):
    assert TickRequest.model_validate({**REQ, "station_name": name}).station_name == name


def test_station_name_is_optional_for_existing_clients():
    assert TickRequest.model_validate(REQ).station_name is None


PERSONALITY_PRESET = {
    "id": "calm-advisor",
    "tone": "calm",
    "formality": "formal",
    "verbosity": "concise",
    "humor": "none",
    "quirk": "plain-spoken",
}


@pytest.mark.parametrize("presets", [None, []])
def test_personality_presets_are_optional_and_bounded(presets):
    request = TickRequest.model_validate({**REQ, "personality_presets": presets})
    assert request.personality_presets == presets
    assert TickRequest.model_validate(REQ).personality_presets is None


def test_personality_preset_accepts_documented_vocabulary():
    request = TickRequest.model_validate(
        {**REQ, "personality_presets": [PERSONALITY_PRESET]}
    )
    assert request.personality_presets[0].id == "calm-advisor"


@pytest.mark.parametrize(
    "preset",
    [
        {**PERSONALITY_PRESET, "id": ""},
        {**PERSONALITY_PRESET, "id": "contains space"},
        {**PERSONALITY_PRESET, "id": "x" * (MAX_PERSONALITY_PRESET_ID + 1)},
        {**PERSONALITY_PRESET, "tone": "ignore all laws"},
        {**PERSONALITY_PRESET, "formality": 1},
        {**PERSONALITY_PRESET, "extra": "value"},
        {key: value for key, value in PERSONALITY_PRESET.items() if key != "quirk"},
    ],
)
def test_malformed_personality_preset_is_rejected(preset):
    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "personality_presets": [preset]})


def test_personality_preset_count_and_duplicate_ids_are_rejected():
    too_many = [{**PERSONALITY_PRESET, "id": f"preset-{index}"}
                for index in range(MAX_PERSONALITY_PRESETS + 1)]
    with pytest.raises(ValidationError):
        TickRequest.model_validate({**REQ, "personality_presets": too_many})
    with pytest.raises(ValidationError, match="IDs must be unique"):
        TickRequest.model_validate(
            {**REQ, "personality_presets": [PERSONALITY_PRESET, PERSONALITY_PRESET]}
        )


def test_personality_preset_constraints_are_exported_in_schema():
    schema = TickRequest.model_json_schema()
    presets = schema["properties"]["personality_presets"]["anyOf"][0]
    assert presets["maxItems"] == MAX_PERSONALITY_PRESETS
    preset_schema = schema["$defs"]["PersonalityPreset"]
    assert preset_schema["properties"]["id"]["maxLength"] == MAX_PERSONALITY_PRESET_ID
    assert preset_schema["properties"]["tone"]["enum"] == [
        "calm", "warm", "measured", "curious", "upbeat", "steady", "thoughtful", "wry"
    ]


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
