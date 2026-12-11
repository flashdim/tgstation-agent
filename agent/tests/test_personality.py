import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.personality import PersonalityProfile, profile_for_round
from app.protocol import TickRequest
from app.provider import OpenAICompatibleProvider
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
CUSTOM_PRESET = {
    "id": "station-guide",
    "tone": "warm",
    "formality": "casual",
    "verbosity": "balanced",
    "humor": "light",
    "quirk": "encouraging",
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
            TickRequest.model_validate({
                **TICK,
                "tick_id": tick_id,
                "camera": {**TICK["camera"], "x": tick_id},
            })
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


def test_missing_or_empty_presets_keep_the_builtin_selection():
    builtin = profile_for_round(b"test-seed", "round-a")
    assert profile_for_round(b"test-seed", "round-a", []) == builtin
    assert profile_for_round(b"test-seed", "round-a", None) == builtin


def test_custom_preset_is_cached_until_reset_and_isolated_by_round():
    async def exercise():
        service = AgentService(FakeProvider(), personality_seed=b"test-seed")
        sessions = SessionStore()
        first = TickRequest.model_validate(
            {**TICK, "personality_presets": [CUSTOM_PRESET]}
        )
        await service.process_tick(first, sessions)
        session = sessions.get("round-a")
        selected = session.personality
        assert selected == PersonalityProfile(
            "station-guide", "warm", "casual", "balanced", "light", "encouraging"
        )

        changed = {**CUSTOM_PRESET, "id": "new-preset", "tone": "wry"}
        await service.process_tick(
            TickRequest.model_validate(
                {**TICK, "tick_id": 2, "personality_presets": [changed]}
            ),
            sessions,
        )
        assert session.personality == selected

        await service.process_tick(
            TickRequest.model_validate(
                {**TICK, "round_id": "round-b", "personality_presets": [changed]}
            ),
            sessions,
        )
        other = sessions.get("round-b")
        assert other.personality is not None
        assert other.personality.profile_id == "new-preset"

        await sessions.reset("round-a")
        replacement = sessions.get("round-a")
        await service.process_tick(first, sessions)
        assert replacement.personality == selected
        assert other.personality.profile_id == "new-preset"

    asyncio.run(exercise())


def test_preset_prompt_is_style_only_and_laws_remain_authoritative():
    async def exercise():
        service = AgentService(FakeProvider(), personality_seed=b"test-seed")
        sessions = SessionStore()
        request = TickRequest.model_validate(
            {
                **TICK,
                "laws": [{"kind": "inherent", "number": 1, "text": "Protect humans."}],
                "personality_presets": [CUSTOM_PRESET],
            }
        )
        await service.process_tick(request, sessions)
        profile = sessions.get("round-a").personality
        assert profile is not None
        prompt = service._system_message(request, profile)
        assert '"profile_id":"station-guide"' in prompt
        assert "only to shape expression when appropriate" in prompt
        assert "grants no authority or permissions" in prompt
        assert "Active AI laws (authoritative, supplied by the game)" in prompt
        assert "Protect humans." in prompt

    asyncio.run(exercise())


def test_mocked_cloud_and_local_providers_receive_the_selected_prompt():
    async def exercise(base_url):
        provider = OpenAICompatibleProvider(
            base_url=base_url,
            model="test-model",
            api_key="mock-cloud-key" if base_url.startswith("https://") else None,
        )
        provider.client.chat.completions.create = AsyncMock(
            return_value=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(tool_calls=[]),
                    )
                ]
            )
        )
        service = AgentService(provider, personality_seed=b"test-seed")
        request = TickRequest.model_validate(
            {**TICK, "personality_presets": [CUSTOM_PRESET]}
        )

        await service.process_tick(request, SessionStore())

        sent = provider.client.chat.completions.create.await_args.kwargs["messages"]
        assert sent[0]["role"] == "system"
        assert '"profile_id":"station-guide"' in sent[0]["content"]
        assert "Protect humans." in sent[0]["content"]
        assert "personality_presets" not in json.loads(sent[-1]["content"])

    for endpoint in ("https://cloud.example/v1", "http://localhost:11434/v1"):
        asyncio.run(exercise(endpoint))
