"""Tests for tick-scheduled prompt behavior."""
from app.personality import profile_for_round
from app.protocol import TickRequest
from app.service import STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS, AgentService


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


def test_status_display_checkin_fires_every_interval_ticks():
    interval = STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS
    prompt = _prompt(interval)
    assert f"Tick {interval} status-display check-in" in prompt
    assert "set_ai_status_display" in prompt


def test_status_display_checkin_is_absent_between_intervals():
    # TickRequest enforces tick_id >= 1; the service additionally guards against 0.
    for tick_id in (1, STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS - 1,
                    STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS + 1,
                    2 * STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS - 5):
        assert "status-display check-in" not in _prompt(tick_id)


def test_status_display_checkin_does_not_displace_scripted_ticks():
    prompt = _prompt(6)
    assert "Tick 6: use toggle_sensors" in prompt
    assert "status-display check-in" not in prompt


def test_prompt_documents_ai_self_state_and_presentation_choice():
    prompt = _prompt(1)
    for field in ("status.floor_bolts", "status.auto_announce_channel",
                  "status.radio_frequency", "status.core_display"):
        assert field in prompt
    # The console station status display actions are a separate mechanism (#205 naming).
    assert "set_status_message and set_status_picture" in prompt
    # Personality-driven presentation choice guidance is always present.
    assert "set_core_display or set_ai_status_display" in prompt