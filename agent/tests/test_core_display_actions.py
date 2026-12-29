"""AI core and presentation controls (issue 29/#46): floor bolts, announcement channel,
core display option and status display emotion.

The agent owns the wire contract only. Which options exist game-side (the exact screen
and emote vocabularies), power/permission revalidation at dispatch and cooldowns are TG's
job; these tests pin the strict argument shapes, the additive self-state echoes and the
guidance rather than any game mechanic.
"""

from pydantic import TypeAdapter, ValidationError

from app.protocol import (
    Action,
    SetAiStatusDisplay,
    SetAutoAnnounceChannel,
    SetCoreDisplay,
    Status,
)
from app.provider import _function_tools, _live_function_declarations

ADAPTER = TypeAdapter(Action)
NEW_ACTIONS = (
    "toggle_floor_bolts",
    "set_auto_announce_channel",
    "set_core_display",
    "set_ai_status_display",
)
STATUS_ECHO_FIELDS = (
    "floor_bolts",
    "auto_announce_channel",
    "radio_frequency",
    "core_display",
)
LEGACY_STATUS = {"name": "AI", "health": 100, "max_health": 100, "power": "normal"}


def test_new_actions_reach_the_wire_untouched():
    samples = {
        "toggle_floor_bolts": {"type": "toggle_floor_bolts"},
        "set_auto_announce_channel": {
            "type": "set_auto_announce_channel", "channel": "Security",
        },
        "set_core_display": {"type": "set_core_display", "option": "Matrix"},
        "set_ai_status_display": {
            "type": "set_ai_status_display", "option": "Very Happy",
        },
    }
    for sample in samples.values():
        action = ADAPTER.validate_python(sample)
        assert action.model_dump(mode="json", exclude_none=True) == sample


def test_floor_bolts_takes_no_arguments():
    try:
        ADAPTER.validate_python({"type": "toggle_floor_bolts", "channel": "Security"})
    except ValidationError:
        return
    raise AssertionError("toggle_floor_bolts must reject extra fields")


def test_display_option_strings_are_strict_but_free_form():
    # Empty and over-long values are rejected; any non-empty bounded string passes so the
    # exact game-side vocabulary stays authoritative (the picker lists may change).
    for field, action in (("channel", "set_auto_announce_channel"),
                          ("option", "set_core_display"),
                          ("option", "set_ai_status_display")):
        try:
            ADAPTER.validate_python({"type": action, field: ""})
        except ValidationError:
            pass
        else:
            raise AssertionError(f"{action} must reject an empty {field}")
        try:
            ADAPTER.validate_python({"type": action, field: "x" * 65})
        except ValidationError:
            pass
        else:
            raise AssertionError(f"{action} must reject a too-long {field}")
        # Free-form bounded strings pass; only the game validates membership.
        ADAPTER.validate_python({"type": action, field: "Syndicat Meow"})


def test_status_self_state_echoes_are_additive_and_round_trip():
    legacy = Status.model_validate(LEGACY_STATUS)
    for name in STATUS_ECHO_FIELDS:
        assert getattr(legacy, name) is None

    full = {**LEGACY_STATUS, "floor_bolts": True, "auto_announce_channel": "Default",
            "radio_frequency": 141.5, "core_display": ":thinking:"}
    parsed = Status.model_validate(full)
    dumped = parsed.model_dump(mode="json", exclude_none=True)
    for name in STATUS_ECHO_FIELDS:
        assert dumped[name] == full[name]


def test_new_action_tool_guidance_is_shared_by_providers():
    functions = {tool["function"]["name"]: tool["function"] for tool in _function_tools()}
    live = {tool["name"]: tool for tool in _live_function_declarations()}

    for name in NEW_ACTIONS:
        assert name in functions and name in live
        assert live[name]["description"] == functions[name]["description"]
        # Guidance must be specific, not the generic provider fallback text.
        assert not functions[name]["description"].startswith("Perform the ")
    assert "Takes no arguments" in functions["toggle_floor_bolts"]["description"]


def test_exact_string_arguments_carry_vocabulary_guidance():
    core_option = SetCoreDisplay.model_fields["option"].description
    status_option = SetAiStatusDisplay.model_fields["option"].description
    channel_field = SetAutoAnnounceChannel.model_fields["channel"].description
    assert ":thinking:" in core_option
    assert "Neutral" in status_option
    assert "Default" in channel_field
    # The user-facing design: options are chosen to fit the personality profile.
    assert "personality" in core_option.lower()
