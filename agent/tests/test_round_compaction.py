"""Proactive bounded round-history compaction (LLM_COMPACT_KEEP_TURNS, agent#217).

These tests pin LLM_ROUND_DIGEST=off: they assert the legacy FIFO record shape.
Structured-digest coverage (the #238 default) lives in tests/test_round_digest.py,
including the flag-off equivalence check against this path.
"""

import asyncio
import html
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.protocol import TickRequest
from app.provider import OpenAICompatibleProvider
from app.round_summary import MAX_SUMMARY_BYTES
from app.service import AgentService, SessionStore


def tick(number=1, round_id="a", law="Protect crew"):
    return TickRequest.model_validate({
        "version": 1,
        "tick_id": number,
        "round_id": round_id,
        "laws": [{"kind": "inherent", "text": law}],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        # Camera moves each tick so no two payloads are byte-identical.
        "camera": {"area": "Bridge", "x": number, "y": 2, "z": 1},
        "events": [],
    })


def radio_message(number, text=None):
    # Attribute-style tool calls, matching how the provider reads them (tool_call.function).
    call = SimpleNamespace(function=SimpleNamespace(
        name="say_radio",
        arguments=json.dumps({
            "type": "say_radio",
            "channel": "Command",
            "message": text if text is not None else f"report {number}",
        }),
    ))
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))])


def silent_provider():
    provider = OpenAICompatibleProvider(base_url="http://localhost/v1", model="primary")
    provider.captured = []

    async def complete(**kwargs):
        provider.captured.append(deepcopy(kwargs))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[]))])

    provider.client.chat.completions.create = AsyncMock(side_effect=complete)
    return provider


def radio_provider(texts=None):
    """Provider whose every tick answers with a say_radio action (per-tick text override)."""
    provider = OpenAICompatibleProvider(base_url="http://localhost/v1", model="primary")
    provider.captured = []

    async def complete(**kwargs):
        number = json.loads(kwargs["messages"][-1]["content"])["tick_id"]
        return radio_message(number, (texts or {}).get(number))

    provider.client.chat.completions.create = AsyncMock(side_effect=complete)
    return provider


def observation(sent_content):
    data = json.loads(sent_content)
    summary = data.get("older_untrusted_summary")
    # The injected value is one html.escape over the stored JSON: unescape once, then parse.
    return data, (json.loads(html.unescape(summary)) if summary else None)


@pytest.fixture(autouse=True)
def _legacy_records_not_digests(monkeypatch):
    """Keep this file on the pre-#238 FIFO record path regardless of the default."""
    monkeypatch.setenv("LLM_ROUND_DIGEST", "off")


@pytest.mark.parametrize("value", ["4", "abc", "-2", "", "0"])
def test_compaction_keep_parses_knob(monkeypatch, value):
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", value)
    expected = 4 if value == "4" else 0
    assert AgentService._compaction_keep() == expected


def test_compaction_keep_defaults_to_four_turns(monkeypatch):
    monkeypatch.delenv("LLM_COMPACT_KEEP_TURNS", raising=False)
    assert AgentService._compaction_keep() == 4


def test_proactive_compaction_folds_older_turns_into_summary(monkeypatch):
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", "1")

    async def exercise():
        provider = silent_provider()
        service = AgentService(provider, personality_seed=b"seed")
        sessions = SessionStore()
        for number in (1, 2, 3):
            await service.process_tick(tick(number), sessions)
        session = sessions.get("a")
        # Only the latest pair stays raw.
        assert len(session.messages) == 2
        records = json.loads(html.unescape(session.summary))
        assert [record["tick"] for record in records] == [1, 2]
        first = records[0]
        assert first["area"] == "Bridge"
        assert first["power"] == "normal"
        assert first["health"] == 100
        # The tick-3 request carried the tick-1 record; tick 2 folded after generation.
        sent, injected = observation(provider.captured[-1]["messages"][-1]["content"])
        assert [record["tick"] for record in injected] == [1]
        assert sent["tick_id"] == 3

    asyncio.run(exercise())


def test_default_retains_four_raw_turns_and_folds_older(monkeypatch):
    # No knob configured: compaction is on by default and keeps four raw turns per round.
    monkeypatch.delenv("LLM_COMPACT_KEEP_TURNS", raising=False)

    async def exercise():
        provider = silent_provider()
        service = AgentService(provider, personality_seed=b"seed")
        sessions = SessionStore()
        for number in (1, 2, 3, 4):
            # Four ticks fit inside the default retained window untouched.
            await service.process_tick(tick(number), sessions)
        session = sessions.get("a")
        assert len(session.messages) == 8
        assert session.summary == ""
        for number in (5, 6):
            # Older pairs fold into the bounded summary once the window is exceeded.
            await service.process_tick(tick(number), sessions)
        session = sessions.get("a")
        assert len(session.messages) == 8
        records = json.loads(html.unescape(session.summary))
        assert [record["tick"] for record in records] == [1, 2]

    asyncio.run(exercise())


@pytest.mark.parametrize("value", ["0"])
def test_knob_zero_disables_proactive_compaction(monkeypatch, value):
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", value)

    async def exercise():
        provider = silent_provider()
        service = AgentService(provider, personality_seed=b"seed")
        sessions = SessionStore()
        for number in (1, 2, 3):
            await service.process_tick(tick(number), sessions)
        session = sessions.get("a")
        # Full raw history retained; nothing folded proactively.
        assert len(session.messages) == 6
        assert session.summary == ""

    asyncio.run(exercise())


@pytest.mark.parametrize("value", ["abc", "-2", "999"])
def test_invalid_or_clamped_knob_retains_history_within_cap(monkeypatch, value):
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", value)

    async def exercise():
        provider = silent_provider()
        service = AgentService(provider, personality_seed=b"seed")
        sessions = SessionStore()
        for number in (1, 2, 3):
            await service.process_tick(tick(number), sessions)
        session = sessions.get("a")
        # Invalid values disable compaction; large values clamp to the history cap. Either way
        # three ticks fit inside the retained window untouched.
        assert len(session.messages) == 6
        assert session.summary == ""

    asyncio.run(exercise())


def test_compacted_records_carry_actions_and_stay_escaped(monkeypatch):
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", "1")

    async def exercise():
        hostile = 'hostile <b>"quoted" & more'
        provider = radio_provider({1: hostile})
        service = AgentService(provider, personality_seed=b"seed")
        sessions = SessionStore()
        for number in (1, 2):
            await service.process_tick(tick(number), sessions)
        session = sessions.get("a")
        # Stored summary is JSON whose string fields carry html-escaped action text.
        records = json.loads(session.summary)
        assert [record["tick"] for record in records] == [1]
        action = records[0]["actions"][0]
        assert action["type"] == "say_radio"
        assert action["channel"] == "Command"
        # The hostile text never lands raw, but survives one unescape round trip exactly.
        assert "<b>" not in session.summary
        assert html.unescape(action["message"]) == hostile
        assert len(session.summary.encode("utf-8")) <= MAX_SUMMARY_BYTES

    asyncio.run(exercise())


def test_compaction_is_deterministic_across_runs(monkeypatch):
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", "1")

    async def exercise():
        summaries = []
        for _ in range(2):
            provider = radio_provider()
            service = AgentService(provider, personality_seed=b"seed")
            sessions = SessionStore()
            for number in (1, 2, 3):
                await service.process_tick(tick(number), sessions)
            summaries.append(sessions.get("a").summary)
        assert summaries[0] == summaries[1]
        assert summaries[0]

    asyncio.run(exercise())
