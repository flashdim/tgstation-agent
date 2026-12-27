"""Tests for the idle-silence directive in the built system message (#243).

Class-A turns complete with narration/audio and zero tool calls; the directive
must be present in every round variant and byte-stable across ticks so it never
contributes to system-instruction churn (#241).
"""
from app.personality import profile_for_round
from app.protocol import TickRequest
from app.service import STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS, AgentService


class FakeProvider:
    async def generate(self, messages):
        return []


DIRECTIVE = (
    "If you have nothing to act on this tick, end the turn producing no text or audio. "
    "Silence is the correct response; do not narrate, comment on, or acknowledge events "
    "you cannot act on."
)


def _tick(**overrides) -> TickRequest:
    base = {
        "version": 1,
        "tick_id": 1,
        "round_id": "silence-directive",
        "laws": [{"kind": "inherent", "number": 1, "text": "Protect humans."}],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 3},
        "events": [],
    }
    base.update(overrides)
    return TickRequest.model_validate(base)


def _prompt(payload: TickRequest, pda_messages: bool = False) -> str:
    service = AgentService(FakeProvider())
    return service._system_message(
        payload, profile_for_round(b"seed", payload.round_id), pda_messages
    )


def test_idle_silence_directive_present_in_quiet_round():
    prompt = _prompt(_tick())
    assert DIRECTIVE in prompt


def test_idle_silence_directive_present_in_busy_round():
    # Busy variant: pda event + pda policy, camera destinations + camera policy,
    # an arrived action result.
    payload = _tick(
        tick_id=3,
        events=[
            {
                "type": "pda",
                "time": 1,
                "source": "Crew",
                "text": "Any reports?",
                "ref": "pda-1",
            }
        ],
        camera={
            "area": "Bridge",
            "x": 1,
            "y": 2,
            "z": 3,
            "destinations": [
                {"ref": "cam-bridge", "kind": "camera", "name": "Bridge Cam", "area": "Bridge"}
            ],
        },
        action_results=[{"action_index": 0, "type": "say_radio", "ok": True}],
    )
    prompt = _prompt(payload, pda_messages=True)
    assert DIRECTIVE in prompt


def test_idle_silence_directive_is_byte_stable_across_ticks():
    # Scripted ticks (6/9/10), status-display check-in ticks and ordinary ticks all
    # interpolate different dynamic segments; the directive itself must never vary.
    tick_ids = sorted(
        set(range(1, 16))
        | {STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS, 2 * STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS}
    )
    prompts = {tick_id: _prompt(_tick(tick_id=tick_id)) for tick_id in tick_ids}
    for tick_id, prompt in prompts.items():
        assert DIRECTIVE in prompt, f"directive missing or altered at tick {tick_id}"
    # Sanity: the variants really do differ (dynamic segments interpolate), so the
    # per-tick directive assertions above are not vacuous.
    assert len(set(prompts.values())) > 1
