"""Per-airlock controls: tool guidance, ref validation and additive state tags.

The agent owns the wire contract only. Which doors accept which action (welded,
unpowered, emagged, firewall-protected) is validated game-side by DM and reported
back as an ``ok=False`` result or a door state tag, so these tests pin the shape of
the request and the guidance rather than any game mechanic.
"""

import asyncio
import json

from pydantic import TypeAdapter, ValidationError

from app.protocol import Action, TickRequest
from app.provider import _function_tools, _live_function_declarations
from app.service import AgentService, SessionStore

CAMERA = {"area": "AI Chamber", "x": 1, "y": 2, "z": 1}
ADAPTER = TypeAdapter(Action)
AIRLOCK_ACTIONS = ("toggle_door_emergency_access", "hack_airlock_control")
AIRLOCK_STATE_TAGS = (
    "welded",
    "emergency_access",
    "no_power",
    "ai_control_disabled",
    "ai_control_hacked",
    "hacking_in_progress",
)


def tick(number, **changes):
    return TickRequest.model_validate({
        "tick_id": number,
        "round_id": "door-control-test",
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


def airlock(ref="airlock-1", **changes):
    return {
        "ref": ref, "kind": "airlock", "name": "Airlock",
        "x": 1, "y": 2, **changes,
    }


def test_airlock_action_guidance_is_shared_by_providers():
    functions = {
        tool["function"]["name"]: tool["function"] for tool in _function_tools()
    }
    live = {tool["name"]: tool for tool in _live_function_declarations()}

    for name in AIRLOCK_ACTIONS:
        assert live[name]["description"] == functions[name]["description"]

    emergency = functions["toggle_door_emergency_access"]["description"]
    # The station-wide console action already owns that name, so the model has to be
    # told which of the two it means before either call is made.
    assert "toggle_emergency_access" in emergency
    assert "station-wide" in emergency
    assert "welded" in emergency and "emagged" in emergency

    hack = functions["hack_airlock_control"]["description"]
    assert "ai_control_disabled" in hack
    # Acceptance is not success: hacking takes ~50s and can be interrupted, so the
    # guidance has to point at the state tag that proves completion.
    assert "about 50 seconds" in hack
    assert "acceptance only" in hack
    assert "ai_control_hacked" in hack


def test_airlock_tools_require_a_door_ref_in_both_providers():
    functions = {
        tool["function"]["name"]: tool["function"] for tool in _function_tools()
    }
    live = {tool["name"]: tool for tool in _live_function_declarations()}

    for name in AIRLOCK_ACTIONS:
        # Parameters are derived from the models, so this fails if a refactor drops
        # door_ref or makes it optional while DM still needs it to resolve a target.
        assert sorted(functions[name]["parameters"]["required"]) == ["door_ref", "type"]
        assert sorted(live[name]["parameters"]["properties"]) == ["door_ref", "type"]


def test_airlock_actions_round_trip_without_extra_fields():
    for action_type in AIRLOCK_ACTIONS:
        payload = {"type": action_type, "door_ref": "[0x1]"}
        action = ADAPTER.validate_python(payload)
        dumped = action.model_dump()

        assert dumped == payload
        assert ADAPTER.validate_python(dumped).model_dump() == dumped


def test_airlock_actions_reject_missing_empty_and_console_style_refs():
    for action_type in AIRLOCK_ACTIONS:
        # No ref at all, an empty one, and a console-style ref name are all rejected:
        # these actions address a single door, not a console or the whole station.
        for invalid in (
            {"type": action_type},
            {"type": action_type, "door_ref": ""},
            {"type": action_type, "console_ref": "[0x1]", "record_ref": "[0x2]"},
        ):
            try:
                ADAPTER.validate_python(invalid)
            except ValidationError:
                continue
            raise AssertionError(f"{invalid!r} should be rejected")
    # The station-wide action keeps its own single-argument console form and stays
    # a different tool: it takes no door_ref at all.
    assert sorted(ADAPTER.validate_python({
        "type": "toggle_emergency_access", "console_ref": "[0x1]",
    }).model_dump()) == ["console_ref", "type"]


def test_airlock_state_tags_are_reported_verbatim_and_additively():
    snapshot = {"entities": [airlock(state=[*AIRLOCK_STATE_TAGS, "some_future_tag"])]}
    payload = tick(1, snapshot=snapshot)

    assert payload.snapshot.entities[0].state == [*AIRLOCK_STATE_TAGS, "some_future_tag"]
    # Rendering the observation must not drop the tags DM just reported.
    observation = json.loads(AgentService(None)._user_message(payload))
    rendered = observation["snapshot"]["entities"][0]["state"]

    assert set(AIRLOCK_STATE_TAGS) <= set(rendered)


def test_airlock_state_defaults_to_empty_and_survives_a_plain_door():
    # Entity.kind is a closed set and DM reports only 'airlock' for door machinery,
    # so a non-airlock door shows up as kind 'other' with no state of its own.
    payload = tick(1, snapshot={"entities": [
        airlock("bolted-door", state=["closed", "bolted"]),
        {"ref": "firelock-1", "kind": "other", "name": "Firelock", "x": 3, "y": 4},
    ]})

    assert payload.snapshot.entities[0].state == ["closed", "bolted"]
    assert payload.snapshot.entities[1].state == []
    # A tick without a snapshot is valid and carries no entities at all.
    assert tick(2).snapshot is None


def test_door_control_actions_reach_the_wire_untouched():
    async def exercise():
        provider = Provider([
            [{"type": "toggle_door_emergency_access", "door_ref": "airlock-1"}],
            [
                {"type": "hack_airlock_control", "door_ref": "airlock-2"},
                # A station-wide emergency toggle is still a different tool entirely.
                {
                    "type": "toggle_emergency_access",
                    "console_ref": "comms-console",
                },
            ],
        ])
        service, sessions = AgentService(provider), SessionStore()
        cut = {"entities": [
            airlock("airlock-1", state=["ai_control_disabled"]),
            airlock("airlock-2", state=["ai_control_disabled", "welded"]),
        ]}

        first = await service.process_tick(tick(1, snapshot=cut), sessions)
        # A differing snapshot (one airlock fewer) so the tick is not skipped as
        # unchanged, and still no communications console for the station-wide action.
        second = await service.process_tick(
            tick(2, snapshot={"entities": [airlock("airlock-1", state=["ai_control_disabled"])]}),
            sessions,
        )

        assert [
            action.model_dump() for action in first.actions
        ] == [{"type": "toggle_door_emergency_access", "door_ref": "airlock-1"}]
        # Per-door actions are not filtered against console or snapshot visibility:
        # service.py's gate covers examine/picture refs and the console-gated set only,
        # so door_ref goes out untouched and DM reports invalid_ref itself (airlock-2 is
        # deliberately absent from this snapshot). The station-wide action, whose ref is
        # a communications console, is still dropped agent-side.
        assert [
            action.model_dump() for action in second.actions
        ] == [{"type": "hack_airlock_control", "door_ref": "airlock-2"}]

    asyncio.run(exercise())