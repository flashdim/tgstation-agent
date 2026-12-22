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
        "round_id": "records-test",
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


RECORDS_CONSOLE = {
    "ref": "records-console", "kind": "records_console",
    "name": "Security Records Console", "x": 1, "y": 2,
}

RECORDS_ACTIONS = ["read_security_records", "read_medical_records"]


def test_records_actions_tool_guidance_is_shared_by_providers():
    functions = {
        tool["function"]["name"]: tool["function"]
        for tool in _function_tools()
    }
    live = {tool["name"]: tool for tool in _live_function_declarations()}

    for name in RECORDS_ACTIONS:
        assert name in functions, f"{name} missing from function tools"
        assert name in live, f"{name} missing from live declarations"
        assert live[name]["description"] == functions[name]["description"]
        assert "kind 'records_console'" in functions[name]["description"]


def test_records_actions_require_records_console_ref():
    for bad in ({}, {"console_ref": ""}):
        try:
            ADAPTER.validate_python({"type": "read_security_records", **bad})
        except ValidationError:
            continue
        raise AssertionError(f"missing/empty console_ref {bad!r} should be rejected")
    action = ADAPTER.validate_python(
        {"type": "read_medical_records", "console_ref": "[0x1]"}
    )
    assert action.console_ref == "[0x1]"


def test_security_records_result_contract():
    result = {
        "action_index": 0,
        "type": "read_security_records",
        "ok": True,
        "security_records": {
            "truncated": False,
            "records": [{
                "name": "John Doe",
                "age": 34,
                "gender": "Male",
                "species": "Human",
                "rank": "Assistant",
                "trim": "Blue",
                "blood_type": "O-",
                "dna_string": "UI-1234567-1",
                "fingerprint": "abc123",
                "voice": "A male voice with a drawl",
                "character_appearance": "Scarred and tired-looking",
                "wanted_status": "arrest",
                "security_note": "Known thief",
                "crimes": [{
                    "name": "Petty Theft",
                    "details": "Stole a tool from the vault",
                    "author": "Officer Smith",
                    "time": "12:00:00",
                    "valid": True,
                }],
                "crimes_truncated": False,
                "citations": [{
                    "name": "Disorderly Conduct",
                    "details": "Started a bar fight",
                    "author": "Officer Jones",
                    "time": "12:05:00",
                    "valid": True,
                    "fine": 100,
                    "paid": False,
                }],
                "citations_truncated": False,
            }],
        },
    }
    request = tick(1, action_results=[result])
    parsed = request.action_results[0]
    assert parsed.security_records.records[0].wanted_status == "arrest"
    assert parsed.security_records.records[0].crimes[0].name == "Petty Theft"
    assert parsed.security_records.records[0].citations[0].fine == 100

    # Payload data is only valid on successful results of the matching action.
    for bad in (
        {"type": "read_security_records", "ok": False,
         "security_records": {"records": []}},
        {"type": "crew_manifest", "ok": True,
         "security_records": {"records": []}},
    ):
        try:
            TickRequest.model_validate({
                "tick_id": 1,
                "round_id": "records-test",
                "laws": [],
                "status": {"name": "AI", "health": 100, "max_health": 100,
                           "power": "normal"},
                "camera": CAMERA,
                "action_results": [{"action_index": 0, **bad}],
            })
        except ValidationError:
            continue
        raise AssertionError(f"mismatched result {bad['type']!r} should be rejected")

    # Unknown wanted statuses are rejected.
    try:
        TickRequest.model_validate({
            "tick_id": 1,
            "round_id": "records-test",
            "laws": [],
            "status": {"name": "AI", "health": 100, "max_health": 100,
                       "power": "normal"},
            "camera": CAMERA,
            "action_results": [{
                "action_index": 0, "type": "read_security_records", "ok": True,
                "security_records": {"records": [
                    {"name": "Crew", "wanted_status": "wanted"},
                ]},
            }],
        })
    except ValidationError:
        pass
    else:
        raise AssertionError("unknown wanted_status should be rejected")


def test_medical_records_result_contract():
    result = {
        "action_index": 0,
        "type": "read_medical_records",
        "ok": True,
        "medical_records": {
            "truncated": True,
            "records": [{
                "name": "Jane Doe",
                "physical_status": "No flaws detected",
                "mental_status": "Stable",
                "medical_notes": [{
                    "author": "Doctor White",
                    "content": "Patient reports headaches",
                    "time": "12:00:00",
                }],
                "notes_truncated": False,
                "minor_disabilities": "Blind in one eye",
                "minor_disabilities_desc": "Lost an eye in a workplace accident",
                "quirk_notes": "Night owl",
                "blood_type": "A+",
            }],
        },
    }
    request = tick(1, action_results=[result])
    parsed = request.action_results[0]
    record = parsed.medical_records.records[0]
    assert record.physical_status == "No flaws detected"
    assert record.medical_notes[0].author == "Doctor White"
    assert parsed.medical_records.truncated is True


def test_record_lists_are_capped():
    records = [{"name": f"Crew {i}"} for i in range(101)]
    try:
        TickRequest.model_validate({
            "tick_id": 1,
            "round_id": "records-test",
            "laws": [],
            "status": {"name": "AI", "health": 100, "max_health": 100,
                       "power": "normal"},
            "camera": CAMERA,
            "action_results": [{
                "action_index": 0, "type": "read_security_records", "ok": True,
                "security_records": {"records": records},
            }],
        })
    except ValidationError:
        pass
    else:
        raise AssertionError("over-cap record list should be rejected")

    crimes = [{
        "name": "x", "details": "y", "author": "z", "time": "t", "valid": True,
    } for _ in range(11)]
    try:
        TickRequest.model_validate({
            "tick_id": 1,
            "round_id": "records-test",
            "laws": [],
            "status": {"name": "AI", "health": 100, "max_health": 100,
                       "power": "normal"},
            "camera": CAMERA,
            "action_results": [{
                "action_index": 0, "type": "read_security_records", "ok": True,
                "security_records": {"records": [{
                    "name": "Crew", "crimes": crimes, "crimes_truncated": True,
                }]},
            }],
        })
    except ValidationError:
        pass
    else:
        raise AssertionError("over-cap crime list should be rejected")


def test_records_actions_use_latest_records_console_snapshot_ref():
    async def exercise():
        provider = Provider([
            [{"type": "read_security_records", "console_ref": "records-console"}],
            [{"type": "read_medical_records", "console_ref": "records-console"}],
            [{"type": "read_security_records", "console_ref": "comms-console"}],
            [{"type": "read_medical_records", "console_ref": "stale-console"}],
        ])
        service, sessions = AgentService(provider), SessionStore()
        # Each tick carries a distinct snapshot so tick_diff does not skip
        # generation as "unchanged".
        first = {"entities": [
            RECORDS_CONSOLE,
            {"ref": "comms-console", "kind": "communications",
             "name": "Communications", "x": 3, "y": 4},
        ]}
        second = {"entities": [
            {**RECORDS_CONSOLE, "x": 2},
            {"ref": "comms-console", "kind": "communications",
             "name": "Communications", "x": 3, "y": 4},
        ]}
        third = {"entities": [
            {**RECORDS_CONSOLE, "x": 3},
            {"ref": "comms-console", "kind": "communications",
             "name": "Communications", "x": 4, "y": 5},
        ]}
        later = {"entities": [
            {"ref": "records-console", "kind": "airlock", "name": "Door", "x": 1, "y": 2},
        ]}
        responses = [
            await service.process_tick(tick(1, snapshot=first), sessions),
            await service.process_tick(tick(2, snapshot=second), sessions),
            await service.process_tick(tick(3, snapshot=third), sessions),
            await service.process_tick(tick(4, snapshot=later), sessions),
        ]
        assert [action.model_dump() for action in responses[0].actions] == [
            {"type": "read_security_records", "console_ref": "records-console"}
        ]
        assert [action.model_dump() for action in responses[1].actions] == [
            {"type": "read_medical_records", "console_ref": "records-console"}
        ]
        # Wrong console kind: dropped before dispatch.
        assert not responses[2].actions
        # Ref is no longer a records console: dropped.
        assert not responses[3].actions

    asyncio.run(exercise())
