"""Tests for the per-tick radio channel vocabulary and pre-dispatch guard (#252).

TG's serializer decides which channels exist each tick, but the model kept proposing
fabricated values ("Default", frequency numbers, department guesses) that TG rejected
late with invalid_channel -- 34 rejections in the Dec 27 storm capture left the AI
effectively mute. The agent now restates the tick's vocabulary in prompt directives and
drops say_radio proposals carrying unlisted channels before dispatch, echoing a bounded
correction so the model stops re-proposing the bad value.
"""
import asyncio
import json

import pytest
from pydantic import TypeAdapter, ValidationError

from app.protocol import (
    MAX_RADIO_CHANNEL_LENGTH,
    MAX_RADIO_CHANNELS,
    Action,
    SayRadio,
    TickRequest,
)
from app.provider import _function_tools, _live_function_declarations
from app.service import AgentService, SessionStore


class ScriptedCalls:
    """Returns queued action models and records every prompt handed to generate()."""

    def __init__(self):
        self.queued = []
        self.seen = []

    async def generate(self, messages):
        self.seen.append(messages)
        return self.queued.pop(0) if self.queued else []


def _tick(**overrides) -> TickRequest:
    base = {
        "tick_id": 1,
        "round_id": "radio-vocab",
        "laws": [{"kind": "inherent", "number": 1, "text": "Protect the crew."}],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 1, "destinations": [
            {"ref": "cam-1", "kind": "camera", "name": "Bridge", "area": "Bridge"}
        ]},
        "events": [],
    }
    base.update(overrides)
    return TickRequest.model_validate(base)


def _prompt(payload: TickRequest, radio_correction=None) -> str:
    raw = AgentService(ScriptedCalls())._user_message(payload, radio_correction=radio_correction)
    return raw if isinstance(raw, str) else json.dumps(raw, default=str)


# ---- prompt vocabulary (#252) ----


def test_vocab_is_restate_in_tick_directives():
    raw = _prompt(_tick(radio_channels=["Common", "Supply"]))
    assert "channel must be exactly one of: Common, Supply" in raw
    # The known-invalid values from the storm capture are called out explicitly.
    assert "'Default'" in raw


def test_observation_dump_carries_the_vocabulary():
    raw = _prompt(_tick(radio_channels=["Common", "Supply"]))
    assert '"radio_channels":["Common","Supply"]' in raw
    assert '"radio_channels":null' in _prompt(_tick())


def test_empty_vocab_forbids_radio():
    raw = _prompt(_tick(radio_channels=[]))
    assert "No radio channels are usable this tick" in raw
    assert "exactly one of" not in raw


def test_absent_vocab_keeps_pre_252_prompt():
    raw = _prompt(_tick())
    assert "exactly one of" not in raw
    assert "No radio channels are usable" not in raw


def test_system_instruction_is_byte_stable_across_vocabulary():
    async def scenario():
        service = AgentService(ScriptedCalls())
        store = SessionStore()
        await service.process_tick(_tick(round_id="stab", radio_channels=["Common"]), store)
        personality = store.get("stab").personality
        without = service._system_message(_tick(round_id="stab"), personality)
        with_vocab = service._system_message(
            _tick(round_id="stab", radio_channels=["Common", "Supply"]), personality
        )
        # #241 discipline: per-tick facts never enter the system instruction.
        assert without == with_vocab

    asyncio.run(scenario())


def test_tick9_common_claim_follows_the_vocabulary():
    listed = _prompt(_tick(tick_id=9, radio_channels=["Supply"]))
    assert "say_radio message on a listed channel" in listed
    assert "on Common" not in listed
    offered = _prompt(_tick(tick_id=9, radio_channels=["Common"]))
    assert "say_radio message on Common" in offered
    unreported = _prompt(_tick(tick_id=9))
    assert "say_radio message on Common" in unreported


# ---- correction echo (#252) ----


def test_correction_quotes_the_suppressed_channel():
    raw = _prompt(_tick(tick_id=2), radio_correction="Default")
    assert "used channel 'Default', which was suppressed before dispatch" in raw
    assert "not a usable radio channel" in raw


def test_correction_strips_unsafe_characters_from_echo():
    raw = _prompt(_tick(tick_id=2), radio_correction=r'Bad<>\>&"Channel')
    assert "used channel 'BadChannel'" in raw


def test_correction_falls_back_when_channel_is_all_unsafe():
    raw = _prompt(_tick(tick_id=2), radio_correction="<>\x00\n")
    assert "malformed channel name" in raw
    assert "<'" not in raw and "'>'" not in raw


# ---- pre-dispatch guard (#252) ----


def test_fabricated_channel_suppressed_before_dispatch():
    async def scenario():
        provider = ScriptedCalls()
        provider.queued.append([SayRadio(type="say_radio", channel="Default", message="Station report.")])
        service = AgentService(provider)
        store = SessionStore()
        payload = _tick(tick_id=1, radio_channels=["Common", "Supply"])
        response = await service.process_tick(payload, store)
        assert response.actions == []
        session = store.get(payload.round_id)
        assert session.rejected_radio_channel == "Default"
        assert session.rejected_radio_tick == 1

    asyncio.run(scenario())


def test_listed_channel_dispatches_untouched():
    async def scenario():
        provider = ScriptedCalls()
        provider.queued.append([SayRadio(type="say_radio", channel="Supply", message="Supply ordered.")])
        service = AgentService(provider)
        store = SessionStore()
        payload = _tick(tick_id=1, radio_channels=["Common", "Supply"])
        response = await service.process_tick(payload, store)
        assert [action.type for action in response.actions] == ["say_radio"]
        assert store.get(payload.round_id).rejected_radio_channel is None

    asyncio.run(scenario())


def test_absent_vocab_leaves_channels_to_tg():
    async def scenario():
        provider = ScriptedCalls()
        # Pre-#252 payloads carry no vocabulary: the guard must stay inactive and TG
        # remains the sole referee for channel names.
        provider.queued.append([SayRadio(type="say_radio", channel="Default", message="Legacy behavior.")])
        service = AgentService(provider)
        response = await service.process_tick(_tick(tick_id=1), SessionStore())
        assert [action.type for action in response.actions] == ["say_radio"]

    asyncio.run(scenario())


def test_correction_echoes_then_clears_on_compliance():
    async def scenario():
        provider = ScriptedCalls()
        service = AgentService(provider)
        store = SessionStore()
        round_id = "radio-correction"
        # Tick 1 proposes a fabricated channel: suppressed, correction armed.
        provider.queued.append([SayRadio(type="say_radio", channel="Default", message="Hello?")])
        await service.process_tick(
            _tick(tick_id=1, round_id=round_id, radio_channels=["Common"]), store
        )
        # Tick 2's prompt carries the correction. Each tick carries fresh crew
        # chatter so the unchanged-tick diff guard does not skip generation.
        await service.process_tick(
            _tick(tick_id=2, round_id=round_id, radio_channels=["Common"],
                  events=[{"type": "radio", "time": 2.0, "source": "Crew",
                           "channel": "Common", "text": "Chatter 2"}]),
            store,
        )
        # The generate() message list gains a trailing assistant echo of the
        # dispatched actions after the call, so read the latest user message.
        latest_user = [m["content"] for m in provider.seen[-1] if m["role"] == "user"][-1]
        # Marker is unique to the correction directive; the standing vocabulary
        # directive also says "is suppressed before dispatch" every tick.
        assert "previous say_radio" in latest_user
        # Tick 3 complies with a listed channel: correction cleared.
        provider.queued.append([SayRadio(type="say_radio", channel="Common", message="Copy that.")])
        await service.process_tick(
            _tick(tick_id=3, round_id=round_id, radio_channels=["Common"],
                  events=[{"type": "radio", "time": 3.0, "source": "Crew",
                           "channel": "Common", "text": "Chatter 3"}]),
            store,
        )
        assert store.get(round_id).rejected_radio_channel is None
        # Tick 4 no longer nags.
        await service.process_tick(
            _tick(tick_id=4, round_id=round_id, radio_channels=["Common"],
                  events=[{"type": "radio", "time": 4.0, "source": "Crew",
                           "channel": "Common", "text": "Chatter 4"}]),
            store,
        )
        latest_user = [m["content"] for m in provider.seen[-1] if m["role"] == "user"][-1]
        assert "previous say_radio" not in latest_user

    asyncio.run(scenario())


def test_correction_retires_after_retention_window():
    async def scenario():
        provider = ScriptedCalls()
        service = AgentService(provider)
        store = SessionStore()
        round_id = "radio-retire"
        provider.queued.append([SayRadio(type="say_radio", channel="Default", message="Hello?")])
        await service.process_tick(
            _tick(tick_id=1, round_id=round_id, radio_channels=["Common"]), store
        )
        for tick_id in range(2, 8):
            # Fresh chatter each tick so the unchanged-tick diff guard does not
            # skip generation and every prompt is actually observed.
            await service.process_tick(
                _tick(tick_id=tick_id, round_id=round_id, radio_channels=["Common"],
                      events=[{"type": "radio", "time": float(tick_id),
                               "source": "Crew", "channel": "Common",
                               "text": f"Chatter {tick_id}"}]),
                store,
            )
            latest_user = [m["content"] for m in provider.seen[-1] if m["role"] == "user"][-1]
            showing = "previous say_radio" in latest_user
            assert showing is (tick_id <= 6), f"unexpected correction state at tick {tick_id}"

    asyncio.run(scenario())


# ---- wire schema and tool descriptions (#252) ----


def test_radio_channels_vocab_parsing():
    assert _tick(radio_channels=["Common", "Command"]).radio_channels == ["Common", "Command"]
    assert _tick().radio_channels is None
    assert _tick(radio_channels=[]).radio_channels == []


def test_radio_vocab_entries_are_bounded():
    with pytest.raises(ValidationError):
        _tick(radio_channels=[""])
    with pytest.raises(ValidationError):
        _tick(radio_channels=["c" * (MAX_RADIO_CHANNEL_LENGTH + 1)])
    with pytest.raises(ValidationError):
        _tick(radio_channels=[f"channel-{i}" for i in range(MAX_RADIO_CHANNELS + 1)])


def test_say_radio_channel_is_bounded_like_other_display_options():
    adapter = TypeAdapter(Action)
    ok = adapter.validate_python({"type": "say_radio", "channel": "Command", "message": "hi"})
    assert ok.channel == "Command"
    for channel in ("", "c" * (MAX_RADIO_CHANNEL_LENGTH + 1)):
        with pytest.raises(ValidationError):
            adapter.validate_python(
                {"type": "say_radio", "channel": channel, "message": "hi"}
            )


def test_say_radio_tool_description_pins_the_vocabulary():
    function = next(
        tool["function"] for tool in _function_tools()
        if tool["function"]["name"] == "say_radio"
    )
    live = next(tool for tool in _live_function_declarations() if tool["name"] == "say_radio")
    assert "radio_channels" in function["description"]
    # Both wire shapes share one description (same discipline as state_laws guidance).
    assert function["description"] == live["description"]


def test_auto_announce_description_disambiguates_from_radio():
    function = next(
        tool["function"] for tool in _function_tools()
        if tool["function"]["name"] == "set_auto_announce_channel"
    )
    assert "announcement-only" in function["description"]
    assert "radio_channels" in function["description"]
