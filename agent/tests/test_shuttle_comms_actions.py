import asyncio

from pydantic import TypeAdapter, ValidationError

from app.protocol import Action, TickRequest
from app.provider import _function_tools, _live_function_declarations
from app.service import AgentService, SessionStore

CAMERA = {"area": "AI Chamber", "x": 1, "y": 2, "z": 1}
ADAPTER = TypeAdapter(Action)


def tick(number, **changes):
    return TickRequest.model_validate({
        "tick_id": number,
        "round_id": "shuttle-comms-test",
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


NEW_ACTIONS = [
    "call_emergency_shuttle",
    "set_security_level",
    "toggle_emergency_access",
    "set_status_message",
    "set_status_picture",
]


def test_new_action_tool_guidance_is_shared_by_providers():
    functions = {
        tool["function"]["name"]: tool["function"]
        for tool in _function_tools()
    }
    live = {tool["name"]: tool for tool in _live_function_declarations()}

    for name in NEW_ACTIONS:
        assert name in functions, f"{name} missing from function tools"
        assert name in live, f"{name} missing from live declarations"
        assert live[name]["description"] == functions[name]["description"]

    assert "at least 12 trimmed" in functions["call_emergency_shuttle"]["description"]
    assert "kind 'communications'" in functions["set_security_level"]["description"]
    assert "40 characters" in functions["set_status_message"]["description"]


def test_station_state_and_new_reason_parse():
    request = tick(1, station={
        "shuttle": {
            "mode": "called",
            "time_left_ds": 2400,
            "can_call": False,
            "call_block_reason": "The emergency shuttle is already on its way.",
        },
        "alert_level": "blue",
        "emergency_access": True,
    })
    assert request.station.shuttle.mode == "called"
    assert request.station.shuttle.time_left_ds == 2400
    assert request.station.alert_level == "blue"
    assert request.station.emergency_access is True

    # Station feedback is optional; older senders omit it entirely.
    assert tick(2).station is None

    result = {
        "action_index": 0,
        "type": "call_emergency_shuttle",
        "ok": False,
        "reason": "not_available",
    }
    TickRequest.model_validate({
        "tick_id": 1,
        "laws": [],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": CAMERA,
        "action_results": [result],
    })


def test_new_actions_validate_and_reject_out_of_scope_values():
    assert ADAPTER.validate_python(
        {"type": "call_emergency_shuttle", "reason": "Fire in the medbay"}
    ).reason == "Fire in the medbay"
    assert ADAPTER.validate_python(
        {"type": "set_security_level", "console_ref": "[0x1]", "level": "green"}
    ).level == "green"
    assert ADAPTER.validate_python(
        {"type": "toggle_emergency_access", "console_ref": "[0x1]"}
    ).console_ref == "[0x1]"
    assert ADAPTER.validate_python({
        "type": "set_status_message",
        "console_ref": "[0x1]",
        "upper_text": "EVACUATE",
        "lower_text": "",
    }).upper_text == "EVACUATE"
    assert ADAPTER.validate_python(
        {"type": "set_status_picture", "console_ref": "[0x1]", "picture": "currentalert"}
    ).picture == "currentalert"

    # Only green/blue are silicon-permitted levels.
    for bad_level in ("red", "delta", "GREEN"):
        try:
            ADAPTER.validate_python(
                {"type": "set_security_level", "console_ref": "[0x1]", "level": bad_level}
            )
        except ValidationError:
            continue
        raise AssertionError(f"level {bad_level!r} should be rejected")

    # Status lines are capped at 40 characters.
    try:
        ADAPTER.validate_python({
            "type": "set_status_message",
            "console_ref": "[0x1]",
            "upper_text": "x" * 41,
            "lower_text": "",
        })
    except ValidationError:
        pass
    else:
        raise AssertionError("over-length status line should be rejected")


def test_console_actions_require_latest_communications_snapshot_ref():
    async def exercise():
        provider = Provider([
            [{"type": "set_security_level", "console_ref": "current-console", "level": "blue"}],
            [{"type": "toggle_emergency_access", "console_ref": "stale-console"}],
            [{"type": "set_status_message", "console_ref": "not-a-console",
              "upper_text": "HI", "lower_text": ""}],
            [{"type": "call_emergency_shuttle", "reason": "Fire in the medbay"}],
        ])
        service, sessions = AgentService(provider), SessionStore()
        current = {"entities": [{
            "ref": "current-console", "kind": "communications",
            "name": "Communications Console", "x": 1, "y": 2,
        }]}
        later = {"entities": [
            {"ref": "stale-console", "kind": "airlock", "name": "Door", "x": 1, "y": 2},
        ]}
        responses = [
            await service.process_tick(tick(1, snapshot=current), sessions),
            await service.process_tick(tick(2, snapshot=later), sessions),
            await service.process_tick(tick(3, snapshot=current), sessions),
            await service.process_tick(tick(4), sessions),
        ]
        assert [action.model_dump() for action in responses[0].actions] == [
            {"type": "set_security_level", "console_ref": "current-console", "level": "blue"}
        ]
        # Ref is no longer a communications entity: dropped before dispatch.
        assert not responses[1].actions
        # A ref that was never in the latest snapshot: dropped.
        assert not responses[2].actions
        # Shuttle calls need no console ref and pass through unchanged.
        assert [action.model_dump() for action in responses[3].actions] == [
            {"type": "call_emergency_shuttle", "reason": "Fire in the medbay"}
        ]

    asyncio.run(exercise())
