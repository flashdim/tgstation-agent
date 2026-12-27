"""Tests for the unconditional narration-forbidden directive (#243).

Class-A turns complete with narration/audio and zero tool calls; the directive
must be present in every round variant and byte-stable across ticks so it never
contributes to system-instruction churn (#241). The #246 wording conditioned
silence on "nothing to act on", which never bound because every tick carries
narratable data (Dec 27 verification window, issue #243); this directive is
unconditional.
"""
from app.personality import profile_for_round
from app.protocol import TickRequest
from app.service import STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS, AgentService


class FakeProvider:
    async def generate(self, messages):
        return []


# Fragments of the appended directive block; all must appear together.
FRAGMENTS = (
    "Output rules for every tick",
    "never describe tick data",
    "must be expressed as a tool call",
    "must end with zero output",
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


def _prompt(payload: TickRequest) -> str:
    service = AgentService(FakeProvider())
    return service._system_message(
        payload, profile_for_round(b"seed", payload.round_id)
    )


def test_idle_silence_directive_present_in_quiet_round():
    prompt = _prompt(_tick())
    for fragment in FRAGMENTS:
        assert fragment in prompt, f"directive fragment missing: {fragment!r}"
    # The no-filler half of the pairing must survive verbatim.
    assert "do not act just to fill a turn" in prompt


def test_idle_silence_directive_is_unconditional():
    # The #246 conditional clause ("nothing to act on this tick") let the model
    # rationalise narration on data-carrying ticks; it must not return.
    prompt = _prompt(_tick())
    assert "regardless of how much data it carries" in prompt
    assert "nothing to act on this tick" not in prompt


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
    prompt = _prompt(payload)
    for fragment in FRAGMENTS:
        assert fragment in prompt


def test_idle_silence_directive_is_byte_stable_across_ticks():
    # Scripted ticks (6/9/10), status-display check-in ticks and ordinary ticks all
    # interpolate different dynamic segments; the directive itself must never vary.
    tick_ids = sorted(
        set(range(1, 16))
        | {STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS, 2 * STATUS_DISPLAY_CHECKIN_INTERVAL_TICKS}
    )
    prompts = {tick_id: _prompt(_tick(tick_id=tick_id)) for tick_id in tick_ids}
    for tick_id, prompt in prompts.items():
        for fragment in FRAGMENTS:
            assert fragment in prompt, (
                f"directive fragment {fragment!r} missing or altered at tick {tick_id}"
            )
    # Issue #241: with the per-tick facts hoisted to the user message, the
    # system instruction is now byte-identical across every tick variant --
    # a stronger stability guarantee than directive-only checks.
    assert len(set(prompts.values())) == 1
