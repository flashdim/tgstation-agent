"""Model-generated rolling summaries (#239): disabled equivalence, fail-safe paths,
no tick-latency impact, concurrency guard, and digest-schema validation."""

import asyncio
import html
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app import summary_model
from app.digest import (
    MAX_AREAS,
    MAX_CREW,
    empty_digest,
    render_digest,
    update_digest,
    validate_model_digest,
)
from app.protocol import TickRequest
from app.provider import OpenAICompatibleProvider
from app.service import AgentService, SessionStore


@pytest.fixture(autouse=True)
def clean_summary_state():
    yield
    summary_model.guard.reset()
    summary_model.reset_client()


def model_digest(**overrides):
    digest = {
        "areas": {
            "MedBay": {
                "tick": 9,
                "alerts": ["Fire"],
                "lines": [{"t": 9, "ch": "Science", "text": "monkeys everywhere"}],
                "power": "normal",
                "health": 100,
            },
        },
        "crew": {
            "[mob_1]": {
                "tick": 9,
                "name": "Hope McDonohugh",
                "job": "Geneticist",
                "area": "Bridge",
                "lines": [{"t": 9, "text": "slime bounce"}],
            },
        },
    }
    digest.update(overrides)
    return digest


def speech(text, channel="Science", ref="[mob_1]", source="Hope McDonohugh",
           job="Geneticist"):
    return {"type": "radio", "time": 2.0, "source": source, "job": job,
            "channel": channel, "text": text, "speaker_ref": ref}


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
        provider.captured.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(tool_calls=[]))])

    provider.client.chat.completions.create = AsyncMock(side_effect=complete)
    return provider


def compaction_env(monkeypatch):
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", "1")
    monkeypatch.delenv("LLM_ROUND_DIGEST", raising=False)
    monkeypatch.delenv("LLM_SUMMARY_MODEL", raising=False)


async def run_ticks(service, sessions, numbers=(1, 2, 3), round_id="a"):
    for number in numbers:
        await service.process_tick(tick(number, round_id=round_id), sessions)
    return sessions.get(round_id)


async def drain(session):
    """Await the refresh chain (a stale in-flight result re-runs once)."""
    for _ in range(10):
        task = session.model_summary_task
        if task is None or task.done():
            return
        await task


# --- validate_model_digest ---------------------------------------------------


def test_extractive_digest_round_trips_validation():
    digest = empty_digest()
    for i in range(3):
        digest = update_digest(digest, {
            "tick_id": i + 1,
            "camera": {"area": "Bridge"},
            "status": {"power": "normal", "health": 100},
            "events": [{"type": "radio", "time": 1.0, "text": f"line {i}",
                        "speaker_ref": "[mob_1]", "source": "Hope",
                        "channel": "Science"}],
        })
    validated = validate_model_digest(json.loads(render_digest(digest))[0]["digest"])
    assert validated is not None
    # Content round-trips (key order in serialized digests is not a contract).
    assert json.loads(render_digest(validated)) == json.loads(render_digest(digest))


@pytest.mark.parametrize("raw", [
    None,
    "digest",
    [],
    {"areas": [], "crew": {}},
    {"areas": {}, "crew": "nope"},
    {"areas": {"Bridge": "entry"}, "crew": {}},
    {"areas": {"Bridge": {"tick": 1, "lines": [{"text": "no tick"}]}}, "crew": {}},
    {"areas": {"Bridge": {"tick": 1, "alerts": [1]}}, "crew": {}},
    {"areas": {"Bridge": {"tick": 1, "entities": [{"state": []}]}}, "crew": {}},
])
def test_structural_violations_discard(raw):
    assert validate_model_digest(raw) is None


def test_validation_escapes_text_and_enforces_caps():
    raw = {
        "areas": {f"Area{i}": {"tick": i} for i in range(12)},
        "crew": {f"[mob_{i}]": {"tick": i, "lines": [{"t": i, "text": "<script>bad</script>"}]}
                 for i in range(10)},
    }
    validated = validate_model_digest(raw)
    assert validated is not None
    assert len(validated["areas"]) <= MAX_AREAS
    assert len(validated["crew"]) <= MAX_CREW
    rendered = render_digest(validated)
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered


# --- service wiring ----------------------------------------------------------


def test_disabled_by_default_never_touches_the_model(monkeypatch):
    compaction_env(monkeypatch)
    monkeypatch.setattr(summary_model, "get_client",
                        lambda: pytest.fail("summary client must not be built when disabled"))

    async def exercise():
        service = AgentService(silent_provider(), personality_seed=b"seed")
        session = await run_ticks(service, SessionStore())
        assert summary_model.summary_model() is None
        assert session.model_summary_task is None
        record = json.loads(html.unescape(session.summary))
        assert set(record[0]) == {"digest"}  # extractive digest shape

    asyncio.run(exercise())


def test_provider_failure_leaves_byte_identical_extractive_summary(monkeypatch):
    compaction_env(monkeypatch)
    monkeypatch.setenv("LLM_SUMMARY_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(
        summary_model, "complete_summary",
        AsyncMock(side_effect=RuntimeError("quota exhausted")),
    )

    async def run():
        service = AgentService(silent_provider(), personality_seed=b"seed")
        session = await run_ticks(service, SessionStore())
        if session.model_summary_task is not None:
            await asyncio.gather(session.model_summary_task, return_exceptions=True)
        return session.summary

    with_model = asyncio.run(run())

    compaction_env(monkeypatch)  # baseline: model disabled entirely
    without_model = asyncio.run(run())
    assert with_model == without_model and with_model


def test_valid_model_output_applies_with_usage_attribution(monkeypatch):
    compaction_env(monkeypatch)
    monkeypatch.setenv("LLM_SUMMARY_MODEL", "gemini-3.5-flash-lite")
    records = []
    from app import diagnostics
    monkeypatch.setattr(diagnostics, "record",
                        lambda level, direction, peer, **fields: records.append(fields))
    release = asyncio.Event()

    async def blocked(*args, **kwargs):
        await release.wait()
        return json.dumps(model_digest()), {
            "prompt_tokens": 4000, "completion_tokens": 120}

    monkeypatch.setattr(summary_model, "complete_summary", blocked)

    async def exercise():
        service = AgentService(silent_provider(), personality_seed=b"seed")
        session = await run_ticks(service, SessionStore())
        extractive = session.summary
        release.set()
        await drain(session)
        assert extractive != session.summary
        digest = json.loads(html.unescape(session.summary))[0]["digest"]
        assert "MedBay" in digest["areas"]
        assert digest["crew"]["[mob_1]"]["name"] == "Hope McDonohugh"
        updated = [f for f in records
                   if f.get("tool_call") == "round_summary.updated" and f.get("result") == "success"]
        assert updated, "model refresh must report round_summary.updated"
        assert updated[-1]["producer"] == "model"
        assert updated[-1]["model"] == "gemini-3.5-flash-lite"
        assert updated[-1]["prompt_tokens"] == 4000
        assert updated[-1]["completion_tokens"] == 120
        assert summary_model.guard.active == 0

    asyncio.run(exercise())


def test_schema_mismatch_keeps_extractive_digest(monkeypatch):
    compaction_env(monkeypatch)
    monkeypatch.setenv("LLM_SUMMARY_MODEL", "summary-model")
    monkeypatch.setattr(
        summary_model, "complete_summary",
        AsyncMock(return_value=("{}", {})),  # missing areas/crew -> discard
    )

    async def exercise():
        service = AgentService(silent_provider(), personality_seed=b"seed")
        session = await run_ticks(service, SessionStore())
        extractive, digest_ref = session.summary, session.digest
        await drain(session)
        assert session.summary == extractive and session.digest is digest_ref
        assert summary_model.guard.active == 0

    asyncio.run(exercise())


def test_timeout_keeps_extractive_digest(monkeypatch):
    compaction_env(monkeypatch)
    monkeypatch.setenv("LLM_SUMMARY_MODEL", "summary-model")
    monkeypatch.setenv("LLM_SUMMARY_TIMEOUT_SECONDS", "0.01")

    async def slow(*args, **kwargs):
        await asyncio.sleep(5)
        return "{}", {}

    monkeypatch.setattr(summary_model, "complete_summary", slow)

    async def exercise():
        service = AgentService(silent_provider(), personality_seed=b"seed")
        session = await run_ticks(service, SessionStore())
        extractive = session.summary
        await drain(session)  # must not raise into the event loop
        assert session.summary == extractive
        assert summary_model.guard.active == 0

    asyncio.run(exercise())


def test_model_text_is_escaped_before_riding_the_slot(monkeypatch):
    compaction_env(monkeypatch)
    monkeypatch.setenv("LLM_SUMMARY_MODEL", "summary-model")
    hostile = model_digest()
    hostile["crew"]["[mob_1]"]["lines"][0]["text"] = "<script>alert('x')</script>"
    monkeypatch.setattr(
        summary_model, "complete_summary",
        AsyncMock(return_value=(json.dumps(hostile), {})),
    )

    async def exercise():
        service = AgentService(silent_provider(), personality_seed=b"seed")
        session = await run_ticks(service, SessionStore())
        await drain(session)
        assert "<script>" not in session.summary
        assert "&lt;script&gt;" in session.summary

    asyncio.run(exercise())


def test_request_path_never_awaits_summarization(monkeypatch):
    compaction_env(monkeypatch)
    monkeypatch.setenv("LLM_SUMMARY_MODEL", "summary-model")
    release = asyncio.Event()

    async def blocked(*args, **kwargs):
        await release.wait()
        return json.dumps(model_digest()), {}

    monkeypatch.setattr(summary_model, "complete_summary", blocked)

    async def exercise():
        service = AgentService(silent_provider(), personality_seed=b"seed")
        sessions = SessionStore()
        session = await run_ticks(service, sessions)
        # The tick path returned while the summarization call is still parked.
        assert not session.model_summary_task.done()
        extractive = session.summary
        release.set()
        await drain(session)
        assert session.summary != extractive

    asyncio.run(exercise())


def test_concurrency_guard_skips_while_one_call_is_in_flight(monkeypatch):
    compaction_env(monkeypatch)
    monkeypatch.setenv("LLM_SUMMARY_MODEL", "summary-model")
    release = asyncio.Event()

    async def blocked(*args, **kwargs):
        await release.wait()
        return json.dumps(model_digest()), {}

    monkeypatch.setattr(summary_model, "complete_summary", blocked)

    async def exercise():
        service = AgentService(silent_provider(), personality_seed=b"seed")
        sessions = SessionStore()
        session = await run_ticks(service, sessions)
        first_task = session.model_summary_task
        assert first_task is not None and not first_task.done()
        # A second round folds while the first summary call is still in flight:
        # the process-wide guard must refuse (skipped, not queued), so no task is made.
        other = await run_ticks(service, sessions, numbers=(4, 5, 6), round_id="b")
        assert other is not session
        assert other.model_summary_task is None
        release.set()
        await drain(session)
        await drain(other)
        assert summary_model.guard.active == 0

    asyncio.run(exercise())


def test_reset_cancels_in_flight_model_summary(monkeypatch):
    compaction_env(monkeypatch)
    monkeypatch.setenv("LLM_SUMMARY_MODEL", "summary-model")
    release = asyncio.Event()

    async def blocked(*args, **kwargs):
        await release.wait()
        return json.dumps(model_digest()), {}

    monkeypatch.setattr(summary_model, "complete_summary", blocked)

    async def exercise():
        service = AgentService(silent_provider(), personality_seed=b"seed")
        sessions = SessionStore()
        session = await run_ticks(service, sessions)
        task = session.model_summary_task
        assert task is not None and not task.done()
        await sessions.reset("a")
        assert task.cancelled() or task.done()
        assert summary_model.guard.active == 0
        release.set()

    asyncio.run(exercise())


def test_summary_model_env_parsing(monkeypatch):
    monkeypatch.delenv("LLM_SUMMARY_MODEL", raising=False)
    assert summary_model.summary_model() is None
    monkeypatch.setenv("LLM_SUMMARY_MODEL", "   ")
    assert summary_model.summary_model() is None
    monkeypatch.setenv("LLM_SUMMARY_MODEL", " gemini-3.5-flash-lite ")
    assert summary_model.summary_model() == "gemini-3.5-flash-lite"

    monkeypatch.setenv("LLM_SUMMARY_MAX_OUTPUT_TOKENS", "99999")
    assert summary_model.max_output_tokens() == 2048
    monkeypatch.setenv("LLM_SUMMARY_TIMEOUT_SECONDS", "not-a-number")
    assert summary_model.timeout_seconds() == summary_model.DEFAULT_TIMEOUT_SECONDS
