"""Tests for tick-scheduled prompt behavior.

Issue #241 moved the per-tick facts (scheduled-behavior hints, PDA-reply
policy, camera-destination policy) out of the system instruction and into
`current_tick_directives` in the latest user message, so the Live session's
system_changed cold starts stay reserved for real law edits.
"""
import json

from app.personality import profile_for_round
from app.protocol import TickRequest
from app.service import STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS, AgentService


class FakeProvider:
    async def generate(self, messages):
        return []


def _tick(tick_id: int, **overrides) -> TickRequest:
    payload = {
        "version": 1,
        "tick_id": tick_id,
        "round_id": "scheduled-behavior",
        "laws": [{"kind": "inherent", "number": 1, "text": "Protect humans."}],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 3},
        "events": [],
    }
    payload.update(overrides)
    return TickRequest.model_validate(payload)


def _service() -> AgentService:
    return AgentService(FakeProvider())


def _directives(tick_id: int, **overrides) -> list[str]:
    service = _service()
    user = json.loads(service._user_message(_tick(tick_id, **overrides)))
    return user.get("current_tick_directives", [])


def _system(tick_id: int, **overrides) -> str:
    payload = _tick(tick_id, **overrides)
    service = _service()
    return service._system_message(
        payload, profile_for_round(b"seed", payload.round_id)
    )


def test_tick_6_prompt_instructs_toggle_sensors():
    assert any("Tick 6: use toggle_sensors" in d for d in _directives(6))


def test_sensor_prompt_is_absent_on_other_ticks():
    for tick_id in (5, 7, 9, 10):
        assert not any("toggle_sensors" in d for d in _directives(tick_id))


def test_status_display_checkin_fires_every_interval_ticks():
    interval = STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS
    directives = _directives(interval)
    assert any(f"Tick {interval} status-display check-in" in d for d in directives)
    assert any("set_ai_status_display" in d for d in directives)


def test_status_display_checkin_is_absent_between_intervals():
    # TickRequest enforces tick_id >= 1; the service additionally guards against 0.
    interval = STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS
    for tick_id in (1, interval - 1, interval + 1, 2 * interval - 5):
        assert not any("status-display check-in" in d for d in _directives(tick_id))


def test_status_display_checkin_does_not_displace_scripted_ticks():
    directives = _directives(6)
    assert any("Tick 6: use toggle_sensors" in d for d in directives)
    assert not any("status-display check-in" in d for d in directives)


def test_ordinary_quiet_tick_carries_no_directives():
    assert _directives(1) == []


def test_pda_policy_rides_in_directives_and_leaves_system_stable():
    pda = _tick(3, events=[{"type": "pda", "time": 1, "source": "Crew",
                            "text": "Any reports?", "ref": "pda-1"}])
    service = _service()
    user = json.loads(service._user_message(pda))
    assert any("For <crew_pda>, reply privately with pda_message" in d
               for d in user["current_tick_directives"])
    assert "For <crew_pda>" not in service._system_message(
        pda, profile_for_round(b"seed", pda.round_id)
    )


def test_camera_policy_rides_in_directives_when_destinations_listed():
    camera = {"area": "Bridge", "x": 1, "y": 2, "z": 3,
              "destinations": [{"ref": "cam-1", "kind": "camera",
                                "name": "Bridge", "area": "Bridge"}]}
    assert any("camera.destinations is the maintained" in d
               for d in _directives(4, camera=camera))
    # A jump request keeps the guidance even when this tick carries no list.
    results = [{"action_index": 0, "type": "jump_to_camera", "ok": True}]
    assert any("camera.destinations is the maintained" in d
               for d in _directives(5, action_results=results))


def test_system_prompt_is_byte_stable_across_ticks():
    # Issue #241: the whole system instruction must not vary with tick id --
    # per-tick facts live in the user message now.
    interval = STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS
    tick_ids = sorted(set(range(1, 35)) | {6, 9, 10, 2 * interval})
    prompts = {_system(t) for t in tick_ids}
    assert len(prompts) == 1


def test_system_prompt_scopes_hoisted_directives_to_current_tick():
    prompt = _system(1)
    assert "current_tick_directives in the latest user message" in prompt
    assert "earlier user message as stale" in prompt
