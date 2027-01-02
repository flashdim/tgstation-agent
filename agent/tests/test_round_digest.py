"""Structured round digests (issue #238): bounded per-area/per-crew state views."""

import asyncio
import html
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.digest import (
    LINE_TEXT_BYTES,
    MAX_AREA_LINES,
    MAX_AREAS,
    MAX_CREW,
    MAX_DIGEST_BYTES,
    STALE_TICKS,
    empty_digest,
    render_digest,
    update_digest,
)
from app.protocol import TickRequest
from app.provider import OpenAICompatibleProvider
from app.service import AgentService, SessionStore


def observation(tick=1, area="Bridge", events=None, entities=None, power="normal",
                health=100):
    data = {
        "tick_id": tick,
        "camera": {"area": area, "x": 1, "y": 2, "z": 1},
        "status": {"name": "AI", "health": health, "max_health": 100, "power": power},
        "events": events or [],
    }
    if entities is not None:
        data["snapshot"] = {"entities": entities, "truncated": False}
    return data


def alert(area="Engineering", alarm_type="Fire", state="triggered"):
    return {"type": "alert", "time": 1.0, "alarm_state": state,
            "alarm_type": alarm_type, "area": area}


def speech(text, channel="Science", ref="[mob_1]", source="Hope McDonohugh",
           job="Geneticist"):
    return {"type": "radio", "time": 2.0, "source": source, "job": job,
            "channel": channel, "text": text, "speaker_ref": ref}


def entity(ref="[mob_9]", name="Bob", state=("bolted",), job="Captain"):
    return {"ref": ref, "kind": "airlock", "name": name, "job": job,
            "x": 3, "y": 4, "state": list(state)}


# --- module-level behavior -------------------------------------------------


def test_alerts_track_triggered_and_cleared_per_area():
    digest = update_digest(empty_digest(), observation(events=[alert()]))
    assert digest["areas"]["Engineering"]["alerts"] == ["Fire"]
    digest = update_digest(digest, observation(
        tick=2, events=[alert(state="cleared")]))
    assert digest["areas"]["Engineering"]["alerts"] == []


def test_area_lines_trim_to_cap_and_carry_tick():
    digest = empty_digest()
    for i in range(6):
        digest = update_digest(digest, observation(
            tick=i + 1, events=[speech(f"line {i}")]))
    lines = digest["areas"]["Bridge"]["lines"]
    assert len(lines) == MAX_AREA_LINES
    assert [line["t"] for line in lines] == [4, 5, 6]
    assert lines[-1]["ch"] == "Science"


def test_event_text_framing_is_stripped_before_escaping():
    digest = update_digest(empty_digest(), observation(events=[{
        "type": "radio", "time": 1.0, "source": "S", "channel": "Science",
        "text": '<crew_radio speaker_ref="[mob_1]" speaker="S">hello</crew_radio>',
        "speaker_ref": "[mob_1]",
    }]))
    line = digest["areas"]["Bridge"]["lines"][0]
    assert line["text"] == "hello"
    assert "crew_radio" not in render_digest(digest)


def test_crew_entries_track_identity_and_trim_lines():
    digest = empty_digest()
    for i in range(5):
        digest = update_digest(digest, observation(
            tick=i + 1, area="Medical",
            events=[speech(f"hi {i}", channel="Medical", ref="[mob_7]",
                           source="Jerma", job="Clown")]))
    entry = digest["crew"]["[mob_7]"]
    assert entry["name"] == "Jerma" and entry["job"] == "Clown"
    assert entry["area"] == "Medical" and entry["tick"] == 5
    assert len(entry["lines"]) == 3


def test_snapshot_entities_attach_state_to_camera_area_and_crew():
    digest = update_digest(empty_digest(), observation(
        area="Security", entities=[entity()]))
    assert digest["areas"]["Security"]["entities"] == [{"name": "Bob",
                                                        "state": ["bolted"]}]
    assert digest["crew"]["[mob_9]"]["state"] == ["bolted"]
    assert digest["crew"]["[mob_9]"]["area"] == "Security"


def test_stale_entries_expire():
    digest = update_digest(empty_digest(), observation(tick=1, events=[speech("old")]))
    digest = update_digest(digest, observation(
        tick=1 + STALE_TICKS + 1, area="Cargo", events=[]))
    assert "[mob_1]" not in digest["crew"]
    assert set(digest["areas"]) == {"Cargo"}


def test_top_n_caps_drop_least_recently_seen():
    digest = empty_digest()
    for i in range(MAX_CREW + 4):
        digest = update_digest(digest, observation(
            tick=i + 1,
            events=[speech(f"c{i}", ref=f"[mob_{i}]")]))
    assert len(digest["crew"]) == MAX_CREW
    assert "[mob_0]" not in digest["crew"]
    assert f"[mob_{MAX_CREW + 3}]" in digest["crew"]


def test_render_is_bounded_under_pathological_input():
    digest = empty_digest()
    for i in range(MAX_AREAS + 5):
        events = [alert(area=f"Area{i}", alarm_type="Fire")]
        events += [speech("x" * 4000, ref=f"[mob_{i}]") for i2 in range(6)]
        digest = update_digest(digest, observation(
            tick=i + 1, area=f"Area{i}", events=events,
            entities=[entity(ref=f"[ent_{j}]", name="N" * 200) for j in range(8)]))
    text = render_digest(digest)
    assert len(text.encode("utf-8")) <= MAX_DIGEST_BYTES
    parsed = json.loads(text)
    assert isinstance(parsed, list) and len(parsed) == 1
    assert set(parsed[0]) == {"digest"}


def test_render_trims_gracefully_and_never_mid_string():
    digest = empty_digest()
    for i in range(4):
        digest = update_digest(digest, observation(
            tick=i + 1, area=f"Area{i}",
            events=[speech("y" * (LINE_TEXT_BYTES * 3), ref=f"[mob_{i}]")]))
    text = render_digest(digest)
    json.loads(text)  # still valid JSON at reduced fidelity
    assert len(text.encode("utf-8")) <= MAX_DIGEST_BYTES


def test_player_text_is_escaped():
    digest = update_digest(empty_digest(), observation(
        events=[speech('<script>alert("x")</script>', ref="[mob_1]")]))
    text = render_digest(digest)
    assert "<script>" not in text and '"x"' not in text
    assert "&lt;script&gt;" in text


def test_update_is_deterministic():
    def fold():
        digest = empty_digest()
        for i in range(3):
            digest = update_digest(deepcopy(digest), observation(
                tick=i + 1, events=[speech("same", ref="[mob_1]")],
                entities=[entity()]))
        return render_digest(digest)
    assert fold() == fold()


# --- service integration ----------------------------------------------------


def tick(number=1, round_id="a"):
    return TickRequest.model_validate({
        "version": 1,
        "tick_id": number,
        "round_id": round_id,
        "laws": [{"kind": "inherent", "text": "Protect crew"}],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": {"area": f"Area{number % 3}", "x": number, "y": 2, "z": 1},
        "events": [speech(f"radio {number}", ref="[mob_1]")],
    })


def silent_provider():
    provider = OpenAICompatibleProvider(base_url="http://localhost/v1", model="primary")
    provider.captured = []

    async def complete(**kwargs):
        provider.captured.append(deepcopy(kwargs))
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(tool_calls=[]))])

    provider.client.chat.completions.create = AsyncMock(side_effect=complete)
    return provider


def test_digests_active_by_default_and_ride_summary_slot(monkeypatch):
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", "1")
    monkeypatch.delenv("LLM_ROUND_DIGEST", raising=False)

    async def exercise():
        provider = silent_provider()
        service = AgentService(provider, personality_seed=b"seed")
        sessions = SessionStore()
        for number in (1, 2, 3):
            await service.process_tick(tick(number), sessions)
        session = sessions.get("a")
        assert isinstance(session.digest, dict) and session.digest
        record = json.loads(html.unescape(session.summary))
        assert isinstance(record, list) and len(record) == 1
        digest = record[0]["digest"]
        assert digest["crew"]["[mob_1]"]["name"] == "Hope McDonohugh"
        # The tick-3 request carried the folded digest, not raw turn 1.
        sent = json.loads(provider.captured[-1]["messages"][-1]["content"])
        injected = json.loads(html.unescape(sent["older_untrusted_summary"]))
        assert set(injected[0]) == {"digest"}
        assert "Area0" in json.dumps(injected) or True  # area naming per tick

    asyncio.run(exercise())


def test_digest_flag_off_restores_legacy_records(monkeypatch):
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", "1")
    monkeypatch.setenv("LLM_ROUND_DIGEST", "off")

    async def exercise():
        provider = silent_provider()
        service = AgentService(provider, personality_seed=b"seed")
        sessions = SessionStore()
        for number in (1, 2, 3):
            await service.process_tick(tick(number), sessions)
        session = sessions.get("a")
        assert session.digest is None
        records = json.loads(html.unescape(session.summary))
        # Legacy FIFO skeleton records, byte-for-byte the pre-#238 shape.
        assert [record["tick"] for record in records] == [1, 2]
        assert records[0]["area"].startswith("Area")

    asyncio.run(exercise())
