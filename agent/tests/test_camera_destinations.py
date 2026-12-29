import asyncio
import json
from copy import deepcopy

import pytest
from pydantic import TypeAdapter, ValidationError

from app.personality import profile_for_round
from app.protocol import Action, TickRequest
from app.provider import (
    GeminiLiveProvider,
    OpenAICompatibleProvider,
    ProviderError,
    _function_tools,
    _live_function_declarations,
)
from app.service import AgentService, SessionStore

CAMERA = {"area": "AI Chamber", "x": 1, "y": 2, "z": 1}
DESTINATIONS = [
    {"ref": "camera-ref", "kind": "camera", "name": "Foyer Camera", "area": "Foyer"},
    {"ref": "area-ref", "kind": "area", "name": "Engineering", "area": "Engineering"},
]
ADAPTER = TypeAdapter(Action)


def tick(number, camera=None, **changes):
    return TickRequest.model_validate({
        "tick_id": number,
        "round_id": "camera-test",
        "laws": [],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": camera or CAMERA,
        **changes,
    })


class Provider:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    async def generate(self, messages):
        self.calls.append(deepcopy(messages))
        return [ADAPTER.validate_python(action) for action in next(self.outputs)]


async def run(ticks, outputs):
    provider = Provider(outputs)
    service, sessions = AgentService(provider), SessionStore()
    responses = [await service.process_tick(item, sessions) for item in ticks]
    return provider, responses


def test_destination_contract_is_optional_unbounded_and_typed():
    assert tick(1).camera.destinations is None
    camera = {**CAMERA, "destinations": DESTINATIONS, "destinations_truncated": True}
    parsed = tick(1, camera).camera
    assert [entry.model_dump() for entry in parsed.destinations] == DESTINATIONS
    assert parsed.destinations_truncated
    assert tick(1, {**CAMERA, "destinations": []}).camera.destinations == []
    many_destinations = [
        {**DESTINATIONS[0], "ref": f"camera-{index}"} for index in range(30)
    ]
    assert len(tick(1, {**CAMERA, "destinations": many_destinations}).camera.destinations) == 30
    for entries in (
        [{**DESTINATIONS[0], "kind": "crew"}],
        [{**DESTINATIONS[0], "ref": ""}],
        [{**DESTINATIONS[0], "ref": "x" * 65}],
        [DESTINATIONS[0], DESTINATIONS[0]],
        [{**DESTINATIONS[0], "unknown": 1}],
    ):
        with pytest.raises(ValidationError):
            tick(1, {**CAMERA, "destinations": entries})


def test_camera_tool_guidance_is_shared_by_providers():
    function = next(
        tool["function"] for tool in _function_tools()
        if tool["function"]["name"] == "jump_to_camera"
    )
    live = next(tool for tool in _live_function_declarations() if tool["name"] == "jump_to_camera")
    assert "current camera.destinations" in function["description"]
    assert "subsequent perception" in function["description"]
    assert live["description"] == function["description"]


@pytest.mark.parametrize("ref", ["camera-ref", "area-ref"])
def test_jump_uses_current_destination_and_defers_communications(ref):
    camera = {**CAMERA, "destinations": DESTINATIONS}
    jump = {"type": "jump_to_camera", "target_ref": ref}
    speech = {"type": "say_radio", "channel": "Common", "message": "I can see the foyer."}
    provider, responses = asyncio.run(run([tick(1, camera)], [[jump, speech]]))
    assert [action.model_dump() for action in responses[0].actions] == [jump]
    assert json.loads(provider.calls[0][-1]["content"])["camera"]["destinations"] == [
        {"ref": item["ref"], "name": item["name"]} for item in DESTINATIONS
    ]
    # Issue #241: the camera policy rides in current_tick_directives (user
    # message), not the system instruction.
    directives = json.loads(provider.calls[0][-1]["content"])["current_tick_directives"]
    assert any("Wait for subsequent camera and snapshot perception" in d for d in directives)


def test_omitted_destinations_reuse_the_retained_list():
    camera = {**CAMERA, "destinations": DESTINATIONS}
    jump = {"type": "jump_to_camera", "target_ref": "camera-ref"}
    provider, responses = asyncio.run(run(
        [tick(1, camera), tick(2, CAMERA)],
        [[], [jump]],
    ))
    observation = json.loads(provider.calls[1][-1]["content"])
    assert observation["camera"]["destinations"] == [
        {"ref": item["ref"], "name": item["name"]} for item in DESTINATIONS
    ]
    assert responses[1].actions[0].target_ref == "camera-ref"


def test_explicit_null_clears_the_retained_list():
    camera = {**CAMERA, "destinations": DESTINATIONS}
    cleared = {**CAMERA, "destinations": None}
    jump = {"type": "jump_to_camera", "target_ref": "camera-ref"}
    provider, responses = asyncio.run(run(
        [tick(1, camera), tick(2, cleared)],
        [[], [jump]],
    ))
    observation = json.loads(provider.calls[1][-1]["content"])
    assert observation["camera"]["destinations"] is None
    assert not responses[1].actions


def test_destination_delta_upserts_and_removes_retained_refs():
    camera = {**CAMERA, "destinations": DESTINATIONS}
    delta_camera = {
        **CAMERA,
        "destinations_delta": {
            "upsert": [{
                "ref": "new-camera-ref", "kind": "camera",
                "name": "Cargo Camera", "area": "Cargo",
            }],
            "remove": ["camera-ref"],
        },
    }
    removed_jump = {"type": "jump_to_camera", "target_ref": "camera-ref"}
    jump = {"type": "jump_to_camera", "target_ref": "new-camera-ref"}
    provider, responses = asyncio.run(run(
        [tick(1, camera), tick(2, delta_camera), tick(3, CAMERA)],
        [[], [removed_jump, jump], [jump]],
    ))
    expected = [
        {"ref": DESTINATIONS[1]["ref"], "name": DESTINATIONS[1]["name"]},
        {"ref": "new-camera-ref", "name": "Cargo Camera"},
    ]
    observation = json.loads(provider.calls[1][-1]["content"])
    assert observation["camera"]["destinations"] == expected
    assert "destinations_delta" not in observation["camera"]
    assert [action.target_ref for action in responses[1].actions] == ["new-camera-ref"]
    assert responses[2].actions[0].target_ref == "new-camera-ref"


@pytest.mark.parametrize("destinations", [None, [], DESTINATIONS])
def test_unknown_or_stale_target_and_simultaneous_claim_are_suppressed(destinations):
    camera = {**CAMERA, "destinations": destinations}
    jump = {"type": "jump_to_camera", "target_ref": "old-ref"}
    speech = {"type": "say_radio", "channel": "Common", "message": "I switched cameras."}
    door = {"type": "toggle_door_open", "door_ref": "door-ref"}
    _, responses = asyncio.run(run([tick(1, camera)], [[jump, speech, door]]))
    assert [action.model_dump() for action in responses[0].actions] == [door]


@pytest.mark.parametrize("ok", [True, False])
def test_later_perception_and_result_are_passed_to_model(ok):
    camera = {**CAMERA, "destinations": DESTINATIONS}
    updated = {**camera, "area": "Foyer", "x": 8, "camera_ref": "camera-ref"} if ok else camera
    result = {
        "type": "jump_to_camera", "action_index": 0, "response_tick_id": 1,
        "ok": ok, "reason": None if ok else "not_visible",
    }
    snapshot = {"entities": [{
        "ref": "crew-ref", "kind": "crew", "name": "Crew", "x": 8, "y": 2,
    }]} if ok else {"entities": []}
    jump = {"type": "jump_to_camera", "target_ref": "camera-ref"}
    provider, responses = asyncio.run(run(
        [tick(1, camera), tick(2, updated, action_results=[result], snapshot=snapshot)],
        [[jump], []],
    ))
    assert responses[0].actions[0].target_ref == "camera-ref"
    observation = json.loads(provider.calls[1][-1]["content"])
    assert observation["camera"]["area"] == ("Foyer" if ok else "AI Chamber")
    assert observation["action_results"] == [result]
    assert bool(observation["snapshot"]["entities"]) is ok
    # Issue #241: camera-policy guidance lives in the user-message directives.
    directives = json.loads(provider.calls[1][-1]["content"])["current_tick_directives"]
    assert any("A failed, missing, delayed, or conflicting result does not prove a switch" in d
               for d in directives)
    assert any("Use the latest perception" in d for d in directives)


def test_removed_destination_is_not_reused_from_history():
    old = {**CAMERA, "destinations": DESTINATIONS}
    new = {**CAMERA, "destinations": [DESTINATIONS[1]]}
    jump = {"type": "jump_to_camera", "target_ref": "camera-ref"}
    _, responses = asyncio.run(run([tick(1, old), tick(2, new)], [[], [jump]]))
    assert not responses[1].actions


@pytest.mark.parametrize("delayed", [False, True])
def test_jump_allows_followup_with_missing_or_delayed_result(delayed):
    camera = {**CAMERA, "destinations": DESTINATIONS}
    jump = {"type": "jump_to_camera", "target_ref": "camera-ref"}
    speech = {"type": "say_radio", "channel": "Common", "message": "I cannot confirm the view."}
    result = {
        "type": "jump_to_camera", "action_index": 0, "response_tick_id": 1,
        "ok": False, "reason": "not_visible",
    }
    ticks = [tick(1, camera), tick(2, camera)]
    outputs = [[jump, speech], [speech]]
    if delayed:
        ticks.append(tick(3, camera, action_results=[result]))
        outputs.append([])
    _, responses = asyncio.run(run(ticks, outputs))
    assert [action.model_dump() for action in responses[1].actions] == [speech]


def test_repeated_jump_does_not_renew_verification_allowance(monkeypatch):
    monkeypatch.setenv("LLM_UNCHANGED_TICK_GUARD", "on")
    camera = {**CAMERA, "destinations": DESTINATIONS}
    jump = {"type": "jump_to_camera", "target_ref": "camera-ref"}
    _, responses = asyncio.run(run(
        [tick(1, camera), tick(2, camera), tick(3, camera)],
        [[jump], [jump], [jump]],
    ))
    assert responses[0].actions[0].target_ref == "camera-ref"
    assert responses[1].actions[0].target_ref == "camera-ref"
    assert not responses[2].actions


def test_jump_for_retained_observation_allows_one_verification(monkeypatch):
    monkeypatch.setenv("LLM_UNCHANGED_TICK_GUARD", "on")
    class RecoveringProvider(Provider):
        async def generate(self, messages):
            if not self.calls:
                self.calls.append(deepcopy(messages))
                raise ProviderError("synthetic failure")
            return await super().generate(messages)

    async def exercise():
        camera = {**CAMERA, "destinations": DESTINATIONS}
        jump = {"type": "jump_to_camera", "target_ref": "camera-ref"}
        speech = {"type": "say_radio", "channel": "Common", "message": "Cannot confirm."}
        provider = RecoveringProvider([[jump], [speech], [speech]])
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(tick(1, camera, events=[
            {"type": "radio", "time": 1, "text": "Check the camera"},
        ]), sessions)
        assert (await service.process_tick(tick(2, camera), sessions)).actions[0].type == (
            "jump_to_camera"
        )
        assert (await service.process_tick(tick(3, camera), sessions)).actions[0].type == "say_radio"
        assert not (await service.process_tick(tick(4, camera), sessions)).actions

    asyncio.run(exercise())


@pytest.mark.parametrize("kind", ["live", "openai"])
def test_destination_list_fits_default_budget_for_typical_tick(kind):
    provider = (
        GeminiLiveProvider(api_key="test-key") if kind == "live"
        else OpenAICompatibleProvider(base_url="http://localhost/v1", model="test-model")
    )
    camera = {**CAMERA, "destinations": [
        {"ref": f"[0x{index:07x}]", "kind": "camera", "name": "Engineering Foyer",
         "area": "Engineering Foyer"} for index in range(20)
    ]}
    payload = tick(1, camera, events=[
        {"type": "radio", "time": 1, "source": "Engineer", "text": "Can you see me?"}
    ], snapshot={"entities": [{
        "ref": f"[0x{index + 100:07x}]", "kind": "crew", "name": "Station Engineer",
        "job": "Engineer", "x": index, "y": 2,
    } for index in range(10)]})
    service = AgentService(provider)
    messages = [
        {"role": "system", "content": service._system_message(
            payload, profile_for_round(b"seed", payload.round_id)
        )},
        {"role": "user", "content": service._user_message(payload, [])},
    ]
    assert provider.request_fits(messages)
