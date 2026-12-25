"""Fire alarm controls: tool guidance, ref validation and additive state tags.

The agent owns the wire contract only. Which panels accept which action (secure
build stage, power, cut trigger/reset wiring, emagged) is validated game-side by DM
and reported back as an ``ok=False`` result or a fire_alarm entity state tag, so these
tests pin the shape of the request and the guidance rather than any game mechanic.
"""

import asyncio
import json

from pydantic import TypeAdapter, ValidationError

from app.protocol import Action, TickRequest
from app.provider import _function_tools, _live_function_declarations
from app.service import AgentService, SessionStore

CAMERA = {"area": "AI Chamber", "x": 1, "y": 2, "z": 1}
ADAPTER = TypeAdapter(Action)
FIRE_ACTIONS = ("trigger_fire_alarm", "reset_fire_alarm")
FIRE_STATE_TAGS = ("no_power", "auto_detect_off")


def tick(number, **changes):
    return TickRequest.model_validate({
        "tick_id": number,
        "round_id": "fire-alarm-control-test",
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


def fire_alarm(ref="fire-alarm-1", **changes):
    return {
        "ref": ref, "kind": "fire_alarm", "name": "Fire alarm",
        "x": 1, "y": 2, **changes,
    }


def test_fire_alarm_action_guidance_is_shared_by_providers():
    functions = {
        tool["function"]["name"]: tool["function"] for tool in _function_tools()
    }
    live = {tool["name"]: tool for tool in _live_function_declarations()}

    for name in (*FIRE_ACTIONS, "set_fire_alarm_auto_detect"):
        assert live[name]["description"] == functions[name]["description"]

    trigger = functions["trigger_fire_alarm"]["description"]
    # The ref has to point at a fire_alarm entity specifically: the generic 'alarm'
    # kind covers area sirens, not panels with sound/reset paths.
    assert "fire_alarm" in trigger and "device_ref" in trigger
    # Sounding is loud and logged game-side, so the guidance carries that weight,
    # and failures must be known to cost nothing before they are attempted.
    assert "admin-logged" in trigger and "cooldown" in trigger

    reset = functions["reset_fire_alarm"]["description"]
    # Reset targets a sounding alarm (state includes 'fire'), but it must also state
    # that no active fire is required: resets are legal on quiet panels game-side, and
    # guidance implying otherwise makes the model refuse "deactivate the alarm" requests.
    # Power/wiring gates belong to DM, but the model must not be told they never matter.
    assert "'fire'" in reset and "wiring" in reset
    assert "not require an active fire" in reset

    auto = functions["set_fire_alarm_auto_detect"]["description"]
    # The flag is area-scoped even though any panel of the area controls it.
    assert "whole area" in auto and "state" in auto


def test_fire_alarm_tools_require_a_device_ref_in_both_providers():
    functions = {
        tool["function"]["name"]: tool["function"] for tool in _function_tools()
    }
    live = {tool["name"]: tool for tool in _live_function_declarations()}

    # Parameters are derived from the models, so this fails if a refactor drops
    # device_ref or makes it optional while DM still needs it to resolve a target.
    for name in FIRE_ACTIONS:
        assert sorted(functions[name]["parameters"]["required"]) == ["device_ref", "type"]
        assert sorted(live[name]["parameters"]["properties"]) == ["device_ref", "type"]

    # The auto-detect toggle additionally pins the boolean state: there is no query
    # form, so asking for the current flag without setting it must be a validation
    # failure rather than a wire action DM has to reject.
    assert sorted(functions["set_fire_alarm_auto_detect"]["parameters"]["required"]) == [
        "device_ref", "state", "type",
    ]
    assert sorted(live["set_fire_alarm_auto_detect"]["parameters"]["properties"]) == [
        "device_ref", "state", "type",
    ]


def test_fire_alarm_actions_round_trip_without_extra_fields():
    payloads = [
        {"type": action_type, "device_ref": "[0x1]"} for action_type in FIRE_ACTIONS
    ] + [
        {"type": "set_fire_alarm_auto_detect", "device_ref": "[0x1]", "state": True},
        {"type": "set_fire_alarm_auto_detect", "device_ref": "[0x1]", "state": False},
    ]
    for payload in payloads:
        action = ADAPTER.validate_python(payload)
        dumped = action.model_dump()

        assert dumped == payload
        assert ADAPTER.validate_python(dumped).model_dump() == dumped


def test_fire_alarm_actions_reject_missing_empty_and_door_style_refs():
    for action_type in FIRE_ACTIONS:
        # No ref at all and an empty one are both rejected: these actions address a
        # single panel, not the area or the station as a whole. Console- and door-
        # style fields do not name a fire alarm target either.
        for invalid in (
            {"type": action_type},
            {"type": action_type, "device_ref": ""},
            {"type": action_type, "door_ref": "[0x1]", "console_ref": "[0x2]"},
        ):
            try:
                ADAPTER.validate_python(invalid)
            except ValidationError:
                continue
            raise AssertionError(f"{invalid!r} should be rejected")
    # The toggle keeps state mandatory in both directions: a missing or wrong-named
    # ref never turns into an implicit read of the current flag.
    for invalid in (
        {"type": "set_fire_alarm_auto_detect", "device_ref": "[0x1]"},
        {"type": "set_fire_alarm_auto_detect", "device_ref": "", "state": True},
        {"type": "set_fire_alarm_auto_detect", "door_ref": "[0x1]", "state": True},
    ):
        try:
            ADAPTER.validate_python(invalid)
        except ValidationError:
            continue
        raise AssertionError(f"{invalid!r} should be rejected")


def test_fire_alarm_state_tags_are_reported_verbatim_and_additively():
    snapshot = {"entities": [
        fire_alarm(state=["fire", *FIRE_STATE_TAGS, "some_future_tag"]),
        # The legacy generic 'alarm' kind keeps its open state list untouched.
        {"ref": "siren-1", "kind": "alarm", "name": "Siren", "x": 5, "y": 6,
         "state": ["alarming"]},
    ]}
    payload = tick(1, snapshot=snapshot)

    assert payload.snapshot.entities[0].state == [
        "fire", *FIRE_STATE_TAGS, "some_future_tag",
    ]
    # Rendering the observation must not drop the tags DM just reported.
    observation = json.loads(AgentService(None)._user_message(payload))
    rendered = observation["snapshot"]["entities"][0]["state"]

    assert set(FIRE_STATE_TAGS) | {"fire", "some_future_tag"} <= set(rendered)
    # State defaults to empty, and a tick without a snapshot stays valid.
    plain = tick(2, snapshot={"entities": [fire_alarm("alarm-quiet")]})
    assert plain.snapshot.entities[0].state == []
    assert tick(3).snapshot is None


def test_fire_alarm_actions_reach_the_wire_untouched():
    async def exercise():
        provider = Provider([
            [{"type": "trigger_fire_alarm", "device_ref": "fire-alarm-1"}],
            [
                {"type": "set_fire_alarm_auto_detect",
                 "device_ref": "fire-alarm-2", "state": False},
                # Reset of a sounding panel is still its own tool entirely.
                {"type": "reset_fire_alarm", "device_ref": "fire-alarm-1"},
            ],
        ])
        service, sessions = AgentService(provider), SessionStore()
        burning = {"entities": [
            fire_alarm("fire-alarm-1", state=["fire"]),
            fire_alarm("fire-alarm-2"),
        ]}

        first = await service.process_tick(tick(1, snapshot=burning), sessions)
        # A differing snapshot (one panel fewer, one newly unpowered) so the tick is
        # not skipped as unchanged. Both refs go out even though fire-alarm-2's tag
        # hints at a gate DM will check: agent-side ref filtering covers only the
        # console/examine/picture sets, so DM reports invalid_ref itself and no-op
        # rejections cost nothing game-side.
        second = await service.process_tick(tick(2, snapshot={"entities": [
            fire_alarm("fire-alarm-1", state=["fire"]),
            fire_alarm("dead-panel", state=["no_power"]),
        ]}), sessions)

        assert [
            action.model_dump() for action in first.actions
        ] == [{"type": "trigger_fire_alarm", "device_ref": "fire-alarm-1"}]
        assert [
            action.model_dump() for action in second.actions
        ] == [
            {"type": "set_fire_alarm_auto_detect",
             "device_ref": "fire-alarm-2", "state": False},
            {"type": "reset_fire_alarm", "device_ref": "fire-alarm-1"},
        ]

    asyncio.run(exercise())
