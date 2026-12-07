"""Opt-in synthetic Live lifecycle evidence, not an in-game readiness test."""

import asyncio
import os
from importlib.metadata import version

import pytest

from app.personality import profile_for_round
from app.protocol import TickRequest
from app.provider import GeminiLiveProvider, ProviderError
from app.service import AgentService

pytestmark = pytest.mark.skipif(
    os.getenv("TGAGENT_LIVE_SESSIONS") != "1",
    reason="set TGAGENT_LIVE_SESSIONS=1 for a billable synthetic Live lifecycle probe",
)


def _messages(service, number, laws, *, request="State your current laws using state_laws."):
    payload = TickRequest.model_validate({
        "version": 1,
        "tick_id": number,
        "round_id": "synthetic-live-lifecycle",
        "laws": laws,
        "status": {"name": "Probe AI", "health": 100, "max_health": 100, "power": "normal"},
        "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 1},
        "events": [
            {"type": "radio", "source": "Synthetic crew", "time": number, "text": request},
            *[
                {
                    "type": "speech",
                    "source": "Synthetic sensor",
                    "time": number,
                    "text": " ".join(
                        f"reading-{number}-{sensor}-{index}" for index in range(20)
                    ),
                }
                for sensor in range(4)
            ],
        ],
    })
    return [
        {
            "role": "system",
            "content": service._system_message(payload, profile_for_round(b"probe", payload.round_id)),
        },
        {"role": "user", "content": service._user_message(payload, [])},
    ]


@pytest.mark.parametrize("selection", ["primary", "fallback"])
def test_real_live_persistence_resumption_compression_and_law_replacement(monkeypatch, selection):
    assert os.getenv("LLM_API_KEY"), "provide a dedicated probe credential"
    model = os.getenv("LLM_MODEL" if selection == "primary" else "LLM_FALLBACK_MODEL")
    if not model:
        pytest.skip(f"no explicit {selection} model configured")
    turns = int(os.getenv("TGAGENT_LIVE_SESSION_TURNS", "16"))
    assert 4 <= turns <= 64, "probe must use 4..64 turns"
    monkeypatch.setenv("LLM_MODEL", model)
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "")
    monkeypatch.setenv("LLM_DIAGNOSTICS", "summary")
    provider = GeminiLiveProvider.from_environment()
    service = AgentService(provider)

    async def exercise():
        session = provider.create_session()
        laws = [{"kind": "inherent", "text": "Assist the synthetic crew."}]
        previous_connection = None
        reused = False
        try:
            for number in range(1, turns + 1):
                actions = await session.generate(_messages(service, number, laws))
                assert actions, "no validated tool proposals; quiet output is not tool-call evidence"
                reused |= previous_connection is not None and session._connection is previous_connection
                previous_connection = session._connection
                # Numeric usage only: never print SDK events, prompts, credentials or handles.
                print({
                    "sdk": version("google-genai"),
                    "model": model,
                    "turn": number,
                    "usage": session.last_usage or "unavailable",
                })
            assert reused, "no consecutive turns reused a connection"
            resumable = bool(session._handle)
            assert resumable, "provider did not supply a safe resumable handle"
            session._rotate = True
            actions = await session.generate(_messages(service, turns + 1, laws))
            assert actions, "forced safe-boundary rotation did not complete"
            rotated = session._connection is not previous_connection
            assert rotated
            previous_connection = session._connection
            await session.generate(_messages(service, turns + 2, []))
            replaced = session._connection is not previous_connection
            assert replaced, "empty current laws must replace setup instructions"
        except ProviderError:
            pytest.fail("Live lifecycle probe failed; inspect metadata-only provider diagnostics")
        finally:
            await session.aclose()

    asyncio.run(exercise())
