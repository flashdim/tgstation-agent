"""Tests for tick-scheduled prompt behavior."""
from app.personality import profile_for_round
from app.protocol import TickRequest
from app.service import AgentService


class FakeProvider:
    async def generate(self, messages):
        return []


def _tick(tick_id: int) -> TickRequest:
    return TickRequest.model_validate(
        {
            "version": 1,
            "tick_id": tick_id,
            "round_id": "scheduled-behavior",
            "laws": [{"kind": "inherent", "number": 1, "text": "Protect humans."}],
            "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
            "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 3},
            "events": [],
        }
    )


def _prompt(tick_id: int) -> str:
    service = AgentService(FakeProvider())
    payload = _tick(tick_id)
    return service._system_message(payload, profile_for_round(b"seed", payload.round_id))


def test_tick_6_prompt_instructs_toggle_sensors():
    prompt = _prompt(6)
    assert "Tick 6: use toggle_sensors" in prompt


def test_sensor_prompt_is_absent_on_other_ticks():
    for tick_id in (5, 7, 9, 10):
        assert "toggle_sensors" not in _prompt(tick_id)