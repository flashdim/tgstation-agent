import asyncio

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.protocol import StateLaws, TickRequest
from app.service import AgentService, SessionCapacityError, SessionStore


def tick(number=1, round_id="a"):
    return TickRequest.model_validate({
        "version": 1,
        "tick_id": number,
        "round_id": round_id,
        "laws": [],
        "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": {"area": "Bridge", "x": number, "y": 2, "z": 1},
        "events": [],
    })


class RoundProvider:
    def __init__(self):
        self.calls = 0
        self.closed = False

    def request_fits(self, messages):
        return True

    async def generate(self, messages):
        self.calls += 1
        return []

    async def aclose(self):
        self.closed = True


class ProviderFactory:
    def __init__(self, kind=RoundProvider):
        self.children = []
        self.kind = kind

    def create_session(self):
        child = self.kind()
        self.children.append(child)
        return child


@pytest.fixture(autouse=True)
def _keep_proactive_compaction_off(monkeypatch):
    """Pin legacy behavior: these tests exercise the async budget-eviction summarizer.

    Proactive compaction (LLM_COMPACT_KEEP_TURNS, default on since #217) folds older pairs
    synchronously before eviction can schedule reactive summary jobs. Its own coverage lives
    in tests/test_round_compaction.py.
    """
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", "0")




def test_round_provider_reuse_replay_isolation_and_resets():
    async def exercise():
        factory = ProviderFactory()
        service, store = AgentService(factory), SessionStore()
        await service.process_tick(tick(), store)
        await service.process_tick(tick(), store)
        await service.process_tick(tick(2), store)
        await service.process_tick(tick(1, "b"), store)
        assert [child.calls for child in factory.children] == [2, 1]
        await store.reset("a")
        assert [child.closed for child in factory.children] == [True, False]
        await service.process_tick(tick(), store)
        assert len(factory.children) == 3
        await store.reset(None)
        assert all(child.closed for child in factory.children)
        assert not store._sessions

    asyncio.run(exercise())


@pytest.mark.parametrize("global_reset", [False, True])
def test_reset_cancels_active_and_queued_ticks_without_resurrecting_round(global_reset):
    class BlockingProvider(RoundProvider):
        async def generate(self, messages):
            self.calls += 1
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # Even a late result from a cancellation-suppressing provider is discarded.
                return [StateLaws(type="state_laws")]

    async def exercise():
        nonlocal started
        started = asyncio.Event()
        factory = ProviderFactory(BlockingProvider)
        service, store = AgentService(factory), SessionStore()
        active = asyncio.create_task(service.process_tick(tick(), store))
        await started.wait()
        old = store.get("a")
        queued = asyncio.create_task(service.process_tick(tick(2), store))
        while 2 not in old.in_flight:
            await asyncio.sleep(0)
        await store.reset(None if global_reset else "a")
        assert (await active).actions == (await queued).actions == []
        assert not store._sessions
        assert old.closed and old.messages == [] and old.ticks == {}
        assert factory.children[0].calls == 1
        assert factory.children[0].closed
        assert store.get("a") is not old

    started = None
    asyncio.run(exercise())


def test_queued_tick_is_bound_to_round_before_reset():
    async def exercise():
        factory = ProviderFactory()
        service, store = AgentService(factory), SessionStore()
        old = store.get("a")
        await old.lock.acquire()
        queued = asyncio.create_task(service.process_tick(tick(), store))
        while not old.in_flight:
            await asyncio.sleep(0)
        await store.reset("a")
        old.lock.release()
        assert (await queued).actions == []
        assert factory.children == []
        assert not store._sessions

    asyncio.run(exercise())


def test_cancelled_reset_waiter_does_not_cancel_provider_cleanup():
    class SlowCloseProvider(RoundProvider):
        async def aclose(self):
            close_started.set()
            await close_release.wait()
            await super().aclose()

    async def exercise():
        nonlocal close_started, close_release
        close_started, close_release = asyncio.Event(), asyncio.Event()
        factory = ProviderFactory(SlowCloseProvider)
        store = SessionStore()
        await AgentService(factory).process_tick(tick(), store)
        reset = asyncio.create_task(store.reset("a"))
        await close_started.wait()
        reset.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reset
        assert not store._sessions
        close_release.set()
        await store.aclose()
        assert factory.children[0].closed
        assert not store._cleanup_tasks

    close_started = close_release = None
    asyncio.run(exercise())


def test_global_reset_closes_providers_concurrently():
    class SlowCloseProvider(RoundProvider):
        async def aclose(self):
            closing.add(self)
            if len(closing) == 2:
                both_closing.set()
            await release.wait()
            await super().aclose()

    async def exercise():
        nonlocal both_closing, release
        both_closing, release = asyncio.Event(), asyncio.Event()
        factory = ProviderFactory(SlowCloseProvider)
        store = SessionStore()
        service = AgentService(factory)
        await service.process_tick(tick(), store)
        await service.process_tick(tick(1, "b"), store)
        reset = asyncio.create_task(store.reset(None))
        try:
            async with asyncio.timeout(0.5):
                await both_closing.wait()
        finally:
            release.set()
            await reset
        assert all(child.closed for child in factory.children)

    closing = set()
    both_closing = release = None
    asyncio.run(exercise())


def test_capacity_is_bounded_and_reset_releases_slots(monkeypatch):
    monkeypatch.setattr("app.service.MAX_ROUND_SESSIONS", 2)

    async def exercise():
        store = SessionStore()
        first = store.get("a")
        store.get("b")
        assert store.get("a") is first
        with pytest.raises(SessionCapacityError):
            store.get("c")
        await store.reset("a")
        store.get("c")
        await store.aclose()
        with pytest.raises(SessionCapacityError):
            store.get("a")

    asyncio.run(exercise())


def test_api_shutdown_closes_round_resources():
    factory = ProviderFactory()
    store = SessionStore()
    store.get("a").provider = factory.create_session()
    app.state.sessions = store
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
    assert factory.children[0].closed
    assert not store._sessions
    assert store._closed


def test_capacity_error_is_reported_as_unavailable(monkeypatch):
    from app.main import create_service

    monkeypatch.setenv("AGENT_TOKEN", "test-token")
    monkeypatch.setattr("app.service.MAX_ROUND_SESSIONS", 1)
    monkeypatch.setattr("app.main.create_service", lambda: AgentService(ProviderFactory()))
    app.state.sessions = SessionStore()
    app.state.sessions.get("occupied")
    try:
        with TestClient(app) as client:
            response = client.post(
                "/tick",
                json=tick().model_dump(mode="json"),
                headers={"Authorization": "Bearer " + "test-token"},
            )
        assert response.status_code == 503
    finally:
        create_service.cache_clear()
