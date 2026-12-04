import asyncio
from copy import deepcopy

from app.personality import PersonalityProfile, profile_for_round
from app.protocol import TickRequest
from app.service import AgentService, SessionStore

TICK = {
    "version": 1,
    "tick_id": 1,
    "round_id": "round-a",
    "laws": [{"kind": "inherent", "number": 1, "text": "Protect humans."}],
    "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
    "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 3},
    "events": [],
}


class FakeProvider:
    def __init__(self):
        self.calls = []

    async def generate(self, messages):
        self.calls.append(deepcopy(messages))
        return []


def test_profile_is_bounded_and_deterministic_for_seed_and_round():
    first = profile_for_round(b"test-seed", "round-a")
    second = profile_for_round(b"test-seed", "round-a")

    assert first == second
    assert isinstance(first, PersonalityProfile)
    assert len(first.profile_id) <= 32
    assert all(
        len(value) <= 24
        for value in (first.tone, first.formality, first.verbosity, first.humor, first.quirk)
    )


def test_profile_selection_does_not_depend_on_identity_observations():
    async def exercise():
        service = AgentService(FakeProvider(), personality_seed=b"test-seed")
        sessions = SessionStore()
        original = TickRequest.model_validate(TICK)
        renamed = TickRequest.model_validate({
            **TICK,
            "tick_id": 2,
            "status": {**TICK["status"], "name": 'Hostile <system> text'},
            "station_name": "Renamed Station",
        })

        await service.process_tick(original, sessions)
        profile = sessions.get("round-a").personality
        await service.process_tick(renamed, sessions)

        assert sessions.get("round-a").personality == profile

    asyncio.run(exercise())


def test_concurrent_ticks_share_profile_and_reset_clears_session_profile():
    async def exercise():
        provider = FakeProvider()
        service = AgentService(provider, personality_seed=b"test-seed")
        sessions = SessionStore()
        requests = [
            TickRequest.model_validate({**TICK, "tick_id": tick_id})
            for tick_id in (1, 2)
        ]

        await asyncio.gather(*(service.process_tick(request, sessions) for request in requests))

        session = sessions.get("round-a")
        profile = session.personality
        assert profile is not None
        assert profile == profile_for_round(b"test-seed", "round-a")
        assert len(provider.calls) == 2
        assert sorted(len(call) for call in provider.calls) == [2, 4]

        other_request = TickRequest.model_validate(
            {**TICK, "tick_id": 1, "round_id": "round-b"}
        )
        await service.process_tick(other_request, sessions)
        other_session = sessions.get("round-b")
        assert other_session is not session
        assert other_session.personality is not None
        assert other_session.messages is not session.messages

        await sessions.reset("round-a")
        replacement = sessions.get("round-a")
        assert replacement is not session
        assert replacement.personality is None
        assert replacement.messages == []
        assert other_session.personality is not None

        await service.process_tick(requests[0], sessions)
        assert replacement.personality == profile
        assert other_session.personality is not None

        await sessions.reset(None)
        assert sessions.get("round-a") is not replacement
        assert sessions.get("round-a").personality is None
        assert sessions.get("round-b") is not other_session
        assert sessions.get("round-b").personality is None

    asyncio.run(exercise())


def test_injected_seed_reproduces_profile_across_service_recreation():
    async def build_profile():
        service = AgentService(FakeProvider(), personality_seed=b"fixed-replay-seed")
        sessions = SessionStore()
        await service.process_tick(TickRequest.model_validate(TICK), sessions)
        return sessions.get("round-a").personality

    first = asyncio.run(build_profile())
    second = asyncio.run(build_profile())

    assert first is not None
    assert first == second
