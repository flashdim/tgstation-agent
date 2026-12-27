import asyncio
import json

import pytest
from pydantic import TypeAdapter, ValidationError

from app.protocol import MAX_STORED_PHOTOS, Action, PdaMessage, TickRequest
from app.provider import _function_tools, _live_function_declarations
from app.service import AgentService, SessionStore

CAMERA = {"area": "AI Chamber", "x": 1, "y": 2, "z": 1}
ADAPTER = TypeAdapter(Action)


def tick(number, **changes):
    return TickRequest.model_validate({
        "tick_id": number,
        "round_id": "attach-photo-test",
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


def test_pda_message_photo_ref_tool_schema_is_flat_nullable():
    function = next(
        tool["function"] for tool in _function_tools()
        if tool["function"]["name"] == "pda_message"
    )
    live = next(tool for tool in _live_function_declarations() if tool["name"] == "pda_message")

    prop = function["parameters"]["properties"]["photo_ref"]
    assert prop["type"] == "string"
    assert prop["nullable"] is True
    assert prop["minLength"] == 1 and prop["maxLength"] == 64
    assert "anyOf" not in prop
    assert "photo_ref" not in function["parameters"]["required"]
    assert live["description"] == function["description"]
    assert live["parameters"]["properties"]["photo_ref"]["nullable"] is True


def test_pda_message_photo_ref_defaults_to_none_and_round_trips():
    plain = PdaMessage(type="pda_message", target_ref="[0x1]", message="hello")
    attached = PdaMessage(
        type="pda_message", target_ref="[0x1]", message="say cheese",
        photo_ref="[photo_2]",
    )

    assert plain.photo_ref is None
    assert "photo_ref" not in plain.model_dump(exclude_none=True)
    action = ADAPTER.validate_python(attached.model_dump(exclude_none=True))
    assert action.photo_ref == "[photo_2]"


def test_tick_accepts_photos_and_rejects_duplicate_or_oversize_refs():
    photos = [{"ref": "[photo_1]", "name": "Image 1"}, {"ref": "[photo_2]", "name": "Image 2"}]
    request = tick(1, photos=photos)
    assert [photo.ref for photo in request.photos] == ["[photo_1]", "[photo_2]"]

    with pytest.raises(ValidationError):
        tick(1, photos=[{"ref": "[photo_1]", "name": "a"}, {"ref": "[photo_1]", "name": "b"}])
    with pytest.raises(ValidationError):
        tick(1, photos=[
            {"ref": f"[photo_{index}]", "name": "x"} for index in range(MAX_STORED_PHOTOS + 1)
        ])


def test_photos_reach_the_model_observation_as_null_or_list():
    service = AgentService(None)

    without = json.loads(service._user_message(tick(1)))
    assert without["photos"] is None

    with_photos = json.loads(service._user_message(tick(2, photos=[
        {"ref": "[photo_1]", "name": "Image 1"},
    ])))
    assert with_photos["photos"] == [{"ref": "[photo_1]", "name": "Image 1"}]


def test_photos_carry_the_first_seen_tick_into_model_observations():
    async def exercise():
        observed = []

        class CapturingProvider:
            def __init__(self, outputs):
                self.outputs = iter(outputs)

            async def generate(self, messages):
                observed.append(json.loads(messages[-1]["content"]))
                return [ADAPTER.validate_python(action) for action in next(self.outputs)]

        service, sessions = AgentService(CapturingProvider([[], []])), SessionStore()
        await service.process_tick(tick(5, photos=[
            {"ref": "[photo_1]", "name": "Image 1"},
        ]), sessions)
        await service.process_tick(tick(6, photos=[
            {"ref": "[photo_1]", "name": "Image 1"},
            {"ref": "[photo_2]", "name": "Image 2"},
        ]), sessions)

        # The stamp is the tick at which the service first saw each ref, and it stays put.
        assert observed[0]["photos"] == [
            {"ref": "[photo_1]", "name": "Image 1", "first_seen_tick": 5},
        ]
        assert observed[1]["photos"] == [
            {"ref": "[photo_1]", "name": "Image 1", "first_seen_tick": 5},
            {"ref": "[photo_2]", "name": "Image 2", "first_seen_tick": 6},
        ]

    asyncio.run(exercise())


def test_pda_message_photo_ref_passes_through_service_unfiltered():
    async def exercise():
        provider = Provider([[
            {"type": "pda_message", "target_ref": "[0x2104beba]", "message": "say cheese"},
            {
                "type": "pda_message", "target_ref": "[0x2104beba]", "message": "smile",
                "photo_ref": "[photo_1]",
            },
        ]])
        service, sessions = AgentService(provider), SessionStore()
        response = await service.process_tick(tick(1, photos=[
            {"ref": "[photo_1]", "name": "Image 1"},
        ]), sessions)

        actions = [action.model_dump(exclude_none=True) for action in response.actions]
        assert actions == [
            {"type": "pda_message", "target_ref": "[0x2104beba]", "message": "say cheese"},
            {
                "type": "pda_message", "target_ref": "[0x2104beba]", "message": "smile",
                "photo_ref": "[photo_1]",
            },
        ]

    asyncio.run(exercise())