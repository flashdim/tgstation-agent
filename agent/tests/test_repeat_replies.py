"""Synthetic measurements of repeated radio actions across ticks."""

import asyncio
import json
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from difflib import SequenceMatcher
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from google.genai import types
from pydantic import TypeAdapter

from app.protocol import Action, TickRequest
from app.provider import GeminiLiveProvider, OpenAICompatibleProvider, ProviderError
from app.service import AgentService, SessionStore

QUESTION = "Could someone check the north hall?"
REPLY = {
    "type": "say_radio",
    "channel": "Common",
    "message": "Please report to the bridge now.",
}
PARAPHRASED_REPLY = {
    "type": "say_radio",
    "channel": "Common",
    "message": "Please head to the bridge now.",
}
SUCCESS = {"action_index": 0, "type": "say_radio", "ok": True, "reason": None}
ACTION_ADAPTER = TypeAdapter(Action)


@pytest.fixture(autouse=True)
def isolate_repeat_guard(monkeypatch):
    """Exercise the repeat guard independently of the broader unchanged-tick policy."""
    monkeypatch.setenv("LLM_UNCHANGED_TICK_GUARD", "off")
    # These tests exercise generated repeated proposals; unchanged-context skipping has
    # separate coverage and would correctly prevent those proposals from being generated.
    monkeypatch.setattr("app.service.TickDiff.should_skip", lambda *args, **kwargs: False)


@dataclass(frozen=True)
class Scenario:
    name: str
    later_ticks: tuple[dict, ...]
    outputs: tuple[tuple[dict, ...], ...]
    expected_events: tuple[dict, ...]
    expected_results: list[dict]
    expected_observation: dict
    repeat_kind: str = "exact"


SCENARIOS = [
    Scenario(
        "exact-quiet-success",
        ({"action_results": [SUCCESS]},),
        ((REPLY,), (REPLY,)),
        (),
        [SUCCESS],
        {},
    ),
    Scenario(
        "paraphrase-quiet-success",
        ({"action_results": [SUCCESS]},),
        ((REPLY,), (PARAPHRASED_REPLY,)),
        (),
        [SUCCESS],
        {},
        "paraphrased",
    ),
    Scenario(
        "fresh-repeated-request",
        (
            {
                "action_results": [SUCCESS],
                "events": [
                    {
                        "type": "radio",
                        "time": 2,
                        "source": "Synthetic crew",
                        "channel": "Common",
                        "text": "Please make that announcement again.",
                    }
                ],
            },
        ),
        ((REPLY,), (REPLY,)),
        (
            {
                "source": "Synthetic crew",
                "channel": "Common",
                "text": "Please make that announcement again.",
            },
        ),
        [SUCCESS],
        {},
    ),
    Scenario(
        "different-speaker-channel",
        (
            {
                "action_results": [SUCCESS],
                "events": [
                    {
                        "type": "radio",
                        "time": 2,
                        "source": "Synthetic technician",
                        "channel": "Engineering",
                        "text": "Please report to the bridge now.",
                    }
                ],
            },
        ),
        ((REPLY,), (REPLY,)),
        ({"source": "Synthetic technician", "channel": "Engineering"},),
        [SUCCESS],
        {},
    ),
    Scenario(
        "unrelated-event",
        (
            {
                "action_results": [SUCCESS],
                "events": [
                    {
                        "type": "radio",
                        "time": 2,
                        "source": "Synthetic crew",
                        "channel": "Common",
                        "text": "The vending machine is empty.",
                    }
                ],
            },
        ),
        ((REPLY,), (REPLY,)),
        ({"text": "The vending machine is empty."},),
        [SUCCESS],
        {},
    ),
    Scenario(
        "changed-laws",
        (
            {
                "action_results": [SUCCESS],
                "laws": [
                    {
                        "kind": "supplied",
                        "number": 1,
                        "text": "Prioritize a synthetic evacuation drill.",
                    }
                ],
            },
        ),
        ((REPLY,), (REPLY,)),
        (),
        [SUCCESS],
        {"system_contains": "Prioritize a synthetic evacuation drill."},
    ),
    Scenario(
        "changed-snapshot",
        (
            {
                "action_results": [SUCCESS],
                "snapshot": {
                    "entities": [
                        {
                            "ref": "entity-1",
                            "kind": "alarm",
                            "name": "Synthetic alarm",
                            "x": 4,
                            "y": 5,
                            "state": ["fire"],
                        }
                    ],
                    "truncated": False,
                },
            },
        ),
        ((REPLY,), (REPLY,)),
        (),
        [SUCCESS],
        {"snapshot_entity": "Synthetic alarm"},
    ),
    Scenario(
        "changed-status",
        (
            {
                "action_results": [SUCCESS],
                "status": {
                    "name": "AI-Updated",
                    "health": 45,
                    "max_health": 100,
                    "power": "backup_battery",
                },
            },
        ),
        ((REPLY,), (REPLY,)),
        (),
        [SUCCESS],
        {"status_name": "AI-Updated", "health": 45},
    ),
    Scenario(
        "emergency-broadcast",
        (
            {
                "action_results": [SUCCESS],
                "events": [
                    {
                        "type": "radio",
                        "time": 2,
                        "source": "Synthetic crew",
                        "channel": "Engineering",
                        "text": "Emergency: synthetic smoke alert in the west hall.",
                    }
                ],
            },
        ),
        ((REPLY,), (REPLY,)),
        ({"channel": "Engineering", "text": "Emergency: synthetic smoke alert"},),
        [SUCCESS],
        {},
    ),
    Scenario(
        "failed-action-result",
        (
            {
                "action_results": [
                    {
                        "action_index": 0,
                        "type": "say_radio",
                        "ok": False,
                        "reason": "network_unavailable",
                    }
                ]
            },
        ),
        ((REPLY,), (REPLY,)),
        (),
        [{"action_index": 0, "type": "say_radio", "ok": False, "reason": "network_unavailable"}],
        {},
    ),
    Scenario("absent-action-result", ({},), ((REPLY,), (REPLY,)), (), [], {}),
    Scenario(
        "delayed-action-result",
        ({}, {"action_results": [SUCCESS]}),
        ((REPLY,), (), (REPLY,)),
        (),
        [SUCCESS],
        {},
    ),
]


class ScriptedProvider:
    def __init__(self, outputs: tuple[tuple[dict, ...], ...]):
        self.outputs = [list(batch) for batch in outputs]
        self.calls: list[list[dict[str, str]]] = []

    async def generate(self, messages: list[dict[str, str]]) -> list[Action]:
        self.calls.append(deepcopy(messages))
        return [ACTION_ADAPTER.validate_python(action) for action in self.outputs.pop(0)]


@dataclass(frozen=True)
class RepeatMeasurement:
    kind: str
    prior_action: dict
    current_action: dict
    provider_saw_question: bool
    provider_saw_prior_action: bool
    current_user_turn: dict


def measure_repeated_say_radio(
    calls: list[list[dict[str, str]]], responses: list[list[Action]], question: str
) -> RepeatMeasurement | None:
    """Detect exact/lexically similar output and report what the provider received."""
    if len(calls) < 2 or len(responses) != len(calls):
        return None
    prior_actions = [
        action.model_dump(mode="json") for action in responses[0] if action.type == "say_radio"
    ]
    current_actions = [
        action.model_dump(mode="json") for action in responses[-1] if action.type == "say_radio"
    ]
    for prior in prior_actions:
        for current in current_actions:
            if prior["channel"] != current["channel"]:
                continue
            ratio = SequenceMatcher(
                None, prior["message"].casefold(), current["message"].casefold()
            ).ratio()
            if prior["message"] == current["message"]:
                kind = "exact"
            elif ratio >= 0.65:
                kind = "paraphrased"
            else:
                continue
            history = calls[-1][1:-1]
            history_users = [message["content"] for message in history if message["role"] == "user"]
            history_actions = [
                action
                for message in history
                if message["role"] == "assistant"
                for action in json.loads(message["content"])
            ]
            return RepeatMeasurement(
                kind=kind,
                prior_action=prior,
                current_action=current,
                provider_saw_question=any(question in content for content in history_users),
                provider_saw_prior_action=prior in history_actions,
                current_user_turn=json.loads(calls[-1][-1]["content"]),
            )
    return None


def _tick(tick_id: int, overrides: dict | None = None) -> TickRequest:
    payload = {
        "version": 1,
        "tick_id": tick_id,
        "round_id": "synthetic-repeat-evaluation",
        "laws": [{"kind": "inherent", "number": 1, "text": "Protect synthetic crew."}],
        "status": {
            "name": "Synthetic AI",
            "health": 100,
            "max_health": 100,
            "power": "normal",
        },
        "camera": {"area": "Synthetic Bridge", "x": 1, "y": 2, "z": 1},
        "events": [],
    }
    if tick_id == 1:
        payload["events"] = [
            {
                "type": "radio",
                "time": 1,
                "source": "Synthetic crew",
                "channel": "Common",
                "text": QUESTION,
            }
        ]
    payload.update(deepcopy(overrides or {}))
    return TickRequest.model_validate(payload)


async def _run_scenario(scenario: Scenario):
    provider = ScriptedProvider(scenario.outputs)
    service = AgentService(provider, personality_seed=b"synthetic-repeat-test")
    sessions = SessionStore()
    ticks = [_tick(1)] + [
        _tick(index, overrides) for index, overrides in enumerate(scenario.later_ticks, start=2)
    ]
    responses = [await service.process_tick(tick, sessions) for tick in ticks]
    return provider, responses


@pytest.fixture(autouse=True)
def _keep_proactive_compaction_off(monkeypatch):
    """Pin legacy behavior: these tests assert on raw multi-turn history.

    Proactive compaction (LLM_COMPACT_KEEP_TURNS, default on since #217) folds older pairs into
    the bounded summary instead of retaining them raw. Its own coverage lives in
    tests/test_round_compaction.py; this file targets mechanisms that need full raw context.
    """
    monkeypatch.setenv("LLM_COMPACT_KEEP_TURNS", "0")




@pytest.mark.parametrize("scenario", SCENARIOS[1:], ids=lambda scenario: scenario.name)
def test_synthetic_repeat_scenarios_expose_outputs_and_provider_context(scenario: Scenario):
    provider, responses = asyncio.run(_run_scenario(scenario))
    measurement = measure_repeated_say_radio(
        provider.calls, [response.actions for response in responses], QUESTION
    )

    assert measurement is not None
    assert measurement.kind == scenario.repeat_kind
    assert measurement.provider_saw_question
    assert measurement.provider_saw_prior_action
    assert len(measurement.current_user_turn["events"]) == len(scenario.expected_events)
    assert measurement.current_user_turn["action_results"] == [
        {**result, "response_tick_id": None} for result in scenario.expected_results
    ]
    for actual, expected in zip(
        measurement.current_user_turn["events"], scenario.expected_events, strict=True
    ):
        for key, value in expected.items():
            if key == "text":
                assert value in actual[key]
            else:
                assert actual[key] == value
    if "system_contains" in scenario.expected_observation:
        assert scenario.expected_observation["system_contains"] in provider.calls[-1][0]["content"]
        assert "Protect synthetic crew." not in provider.calls[-1][0]["content"]
    if "snapshot_entity" in scenario.expected_observation:
        assert (
            measurement.current_user_turn["snapshot"]["entities"][0]["name"]
            == (scenario.expected_observation["snapshot_entity"])
        )
    if "status_name" in scenario.expected_observation:
        assert (
            measurement.current_user_turn["status"]["name"]
            == (scenario.expected_observation["status_name"])
        )
        assert (
            measurement.current_user_turn["status"]["health"]
            == (scenario.expected_observation["health"])
        )


def test_successful_quiet_tick_does_not_repeat_a_radio_action():
    provider, responses = asyncio.run(_run_scenario(SCENARIOS[0]))
    measurement = measure_repeated_say_radio(
        provider.calls, [response.actions for response in responses], QUESTION
    )

    assert measurement is None


def _provider_conversation() -> list[dict[str, str]]:
    historical_action = json.dumps([REPLY], separators=(",", ":"))
    previous_tick = json.dumps(
        {
            "events": [
                {
                    "type": "radio",
                    "text": f'<crew_radio speaker="Synthetic crew">{QUESTION}</crew_radio>',
                }
            ]
        },
        separators=(",", ":"),
    )
    current_tick = json.dumps({"events": [], "action_results": [SUCCESS]}, separators=(",", ":"))
    return [
        {"role": "system", "content": "Active synthetic laws"},
        {"role": "user", "content": previous_tick},
        {"role": "assistant", "content": historical_action},
        {"role": "user", "content": current_tick},
    ]


def test_gemini_live_serializes_prior_action_history_as_model_text(monkeypatch):
    class Session:
        def __init__(self):
            self.client_content = AsyncMock()
            self.realtime_input = AsyncMock()

        async def send_client_content(self, **kwargs):
            await self.client_content(**kwargs)

        async def send_realtime_input(self, **kwargs):
            await self.realtime_input(**kwargs)

        async def receive(self):
            yield types.LiveServerMessage(
                tool_call=types.LiveServerToolCall(
                    function_calls=[types.FunctionCall(name="say_radio", args=REPLY)]
                )
            )

    session = Session()

    class Client:
        def __init__(self, **_kwargs):
            self.aio = self
            self.live = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        @asynccontextmanager
        async def connect(self, **_kwargs):
            yield session

    monkeypatch.setattr("app.provider.genai.Client", Client)
    messages = _provider_conversation()
    asyncio.run(GeminiLiveProvider(api_key="synthetic-test-key").generate(messages))

    sent = session.client_content.await_args.kwargs
    assert [turn["role"] for turn in sent["turns"]] == ["user", "model"]
    assert QUESTION in sent["turns"][0]["parts"][0]["text"]
    assert sent["turns"][1]["parts"][0]["text"] == json.dumps([REPLY], separators=(",", ":"))
    session.realtime_input.assert_awaited_once_with(text=messages[-1]["content"])


def test_openai_compatible_sends_prior_action_history_as_assistant_text():
    provider = OpenAICompatibleProvider(base_url="http://localhost/v1", model="synthetic")
    provider.client.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        tool_calls=[
                            SimpleNamespace(
                                function=SimpleNamespace(
                                    name="say_radio", arguments=json.dumps(REPLY)
                                )
                            )
                        ]
                    )
                )
            ]
        )
    )
    messages = _provider_conversation()

    asyncio.run(provider.generate(messages))

    sent = provider.client.chat.completions.create.await_args.kwargs["messages"]
    assert sent == messages
    assert sent[2] == {"role": "assistant", "content": json.dumps([REPLY], separators=(",", ":"))}
    assert "tool_calls" not in sent[2]


def test_guard_summary_correlation_and_sanitized_suppression(capsys):
    async def run():
        provider = ScriptedProvider(
            ((REPLY,), ({**REPLY, "message": "  PLEASE report  TO the bridge now. "},))
        )
        service = AgentService(provider)
        sessions = SessionStore()
        first = _tick(1)
        first.events[0].event_id = "opaque<id>"
        await service.process_tick(first, sessions)
        second = await service.process_tick(
            _tick(2, {"action_results": [{**SUCCESS, "response_tick_id": 1}]}), sessions
        )
        return provider, second

    provider, response = asyncio.run(run())
    assert response.actions == []
    summary = json.loads(provider.calls[-1][-1]["content"])["recent_outgoing_communications"]
    assert summary[0]["dispatch"] == "ok"
    assert summary[0]["observations_present_not_attribution"] == [
        {"type": "radio", "event_id": "opaque&lt;id&gt;"}
    ]
    assert "not proven answers" in provider.calls[-1][0]["content"]
    output = capsys.readouterr().out
    assert "communication.suppressed" in output
    assert "text_sha256=" in output
    assert REPLY["message"] not in output


def test_guard_can_be_disabled(monkeypatch):
    monkeypatch.setenv("LLM_REPEAT_GUARD", "off")
    _, responses = asyncio.run(_run_scenario(SCENARIOS[0]))
    assert responses[1].actions[0].message == REPLY["message"]


def test_guard_does_not_block_other_channel_or_announcement():
    async def run():
        provider = ScriptedProvider(
            (
                (REPLY,),
                (
                    {**REPLY, "channel": "Engineering"},
                    {"type": "ai_announcement", "message": REPLY["message"]},
                ),
            )
        )
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1), sessions)
        return await service.process_tick(_tick(2, {"action_results": [SUCCESS]}), sessions)

    assert len(asyncio.run(run()).actions) == 2


@pytest.mark.parametrize("timeout", [False, True])
def test_fresh_radio_request_allows_deferred_identical_reply(timeout):
    class DeferredProvider(ScriptedProvider):
        async def generate(self, messages):
            if timeout and len(self.calls) == 1:
                self.calls.append(deepcopy(messages))
                self.outputs.pop(0)
                raise ProviderError("synthetic timeout")
            return await super().generate(messages)

    async def run():
        provider = DeferredProvider(((REPLY,), (), (REPLY,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1), sessions)
        await service.process_tick(
            _tick(2, {
                "action_results": [{**SUCCESS, "response_tick_id": 1}],
                "events": [{"type": "radio", "time": 2, "text": "Please make that announcement again."}],
            }),
            sessions,
        )
        return await service.process_tick(_tick(3), sessions)

    assert asyncio.run(run()).actions[0].model_dump() == REPLY


def test_delayed_explicit_result_and_legacy_ambiguity():
    async def run(explicit):
        provider = ScriptedProvider(((REPLY,), (REPLY,), (REPLY,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1), sessions)
        await service.process_tick(_tick(2), sessions)
        result = {**SUCCESS, **({"response_tick_id": 1} if explicit else {})}
        response = await service.process_tick(_tick(3, {"action_results": [result]}), sessions)
        summary = json.loads(provider.calls[-1][-1]["content"])["recent_outgoing_communications"]
        return response, summary

    response, summary = asyncio.run(run(True))
    assert len(response.actions) == 1
    assert [entry["dispatch"] for entry in summary] == ["ok", "unknown"]
    response, summary = asyncio.run(run(False))
    assert len(response.actions) == 1
    assert [entry["dispatch"] for entry in summary] == ["unknown", "unknown"]


def test_conflicting_or_mismatched_results_do_not_acknowledge():
    async def run(results):
        provider = ScriptedProvider(((REPLY,), (REPLY,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1), sessions)
        response = await service.process_tick(_tick(2, {"action_results": results}), sessions)
        return response, json.loads(provider.calls[-1][-1]["content"])[
            "recent_outgoing_communications"
        ]

    response, summary = asyncio.run(run([SUCCESS, {**SUCCESS, "ok": False}]))
    assert len(response.actions) == 1
    assert summary[0]["dispatch"] == "conflicting"
    response, summary = asyncio.run(run([{**SUCCESS, "response_tick_id": 99}]))
    assert len(response.actions) == 1
    assert summary[0]["dispatch"] == "unknown"


def test_intervening_new_evidence_invalidates_guard_even_if_conditions_revert():
    async def run():
        provider = ScriptedProvider(((REPLY,), (), (REPLY,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1), sessions)
        await service.process_tick(
            _tick(
                2,
                {
                    "events": [{"type": "alert", "time": 2, "text": "fire"}],
                    "action_results": [SUCCESS],
                },
            ),
            sessions,
        )
        return await service.process_tick(_tick(3), sessions)

    assert len(asyncio.run(run()).actions) == 1


def test_reset_and_window_and_storage_bounds():
    async def run():
        from app.ledger import GUARD_WINDOW, MAX_RESPONSES

        provider = ScriptedProvider(
            tuple([(REPLY,)] + [()] * GUARD_WINDOW + [(REPLY,)] + [()] * 20)
        )
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1), sessions)
        await service.process_tick(_tick(2, {"action_results": [SUCCESS]}), sessions)
        for tick_id in range(3, GUARD_WINDOW + 2):
            await service.process_tick(_tick(tick_id), sessions)
        response = await service.process_tick(_tick(GUARD_WINDOW + 2), sessions)
        assert len(response.actions) == 1
        for tick_id in range(GUARD_WINDOW + 3, GUARD_WINDOW + 23):
            await service.process_tick(_tick(tick_id), sessions)
        assert len(sessions.get("synthetic-repeat-evaluation").ledger.responses) == MAX_RESPONSES
        await sessions.reset("synthetic-repeat-evaluation")
        assert not sessions.get("synthetic-repeat-evaluation").ledger.responses

    asyncio.run(run())


def test_delayed_explicit_success_and_replayed_tick_id():
    async def run(replay):
        provider = ScriptedProvider(((REPLY,), (), (REPLY,)))
        service, sessions = AgentService(provider), SessionStore()
        first = await service.process_tick(_tick(1), sessions)
        repeated = await service.process_tick(_tick(1 if replay else 2), sessions)
        final = await service.process_tick(
            _tick(2 if replay else 3, {"action_results": [{**SUCCESS, "response_tick_id": 1}]}),
            sessions,
        )
        return first, repeated, final

    assert asyncio.run(run(False))[2].actions == []
    # An identical tick ID replay is served from the replay cache, so it neither invokes the
    # provider nor creates a second ledger entry that would make response_tick_id ambiguous.
    first, repeated, final = asyncio.run(run(True))
    assert repeated == first
    assert final.actions == []


def test_reset_allows_original_reply_again():
    async def run():
        provider = ScriptedProvider(((REPLY,), (REPLY,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1), sessions)
        await sessions.reset("synthetic-repeat-evaluation")
        return await service.process_tick(_tick(2, {"action_results": [SUCCESS]}), sessions)

    assert len(asyncio.run(run()).actions) == 1


def test_filtered_response_indexes_match_later_results():
    async def run():
        engineering = {**REPLY, "channel": "Engineering"}
        provider = ScriptedProvider(((REPLY,), (REPLY, engineering), (engineering,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1), sessions)
        second = await service.process_tick(_tick(2, {"action_results": [SUCCESS]}), sessions)
        third = await service.process_tick(
            _tick(3, {"action_results": [{**SUCCESS, "response_tick_id": 2}]}), sessions
        )
        return second, third

    second, third = asyncio.run(run())
    assert [action.channel for action in second.actions] == ["Engineering"]
    assert third.actions == []


def test_failed_latest_attempt_does_not_inherit_older_success(monkeypatch):
    async def run():
        provider = ScriptedProvider(((REPLY,), (REPLY,), (REPLY,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1), sessions)
        monkeypatch.setenv("LLM_REPEAT_GUARD", "off")
        await service.process_tick(_tick(2, {"action_results": [SUCCESS]}), sessions)
        monkeypatch.setenv("LLM_REPEAT_GUARD", "on")
        return await service.process_tick(
            _tick(3, {"action_results": [{**SUCCESS, "ok": False, "response_tick_id": 2}]}),
            sessions,
        )

    assert len(asyncio.run(run()).actions) == 1


STATE_LAWS = {"type": "state_laws"}
LAWS_SUCCESS = {"action_index": 0, "type": "state_laws", "ok": True, "response_tick_id": 1}
LAWS_REQUEST = {
    "type": "radio", "time": 1, "source": "Synthetic crew", "text": "State your laws."
}


def test_state_laws_success_survives_timeout_and_long_quiet_history():
    class TimeoutProvider(ScriptedProvider):
        async def generate(self, messages):
            if len(self.calls) == 1:
                self.calls.append(deepcopy(messages))
                raise ProviderError("synthetic timeout")
            return await super().generate(messages)

    async def run():
        provider = TimeoutProvider(tuple([(STATE_LAWS,)] + [()] * 18 + [(STATE_LAWS,)]))
        service, sessions = AgentService(provider), SessionStore()
        first = await service.process_tick(_tick(1, {"events": [LAWS_REQUEST]}), sessions)
        timeout = await service.process_tick(_tick(2, {"action_results": [LAWS_SUCCESS]}), sessions)
        for tick_id in range(3, 21):
            await service.process_tick(_tick(tick_id), sessions)
        final = await service.process_tick(_tick(21), sessions)
        return provider, first, timeout, final

    provider, first, timeout, final = asyncio.run(run())
    assert first.actions[0].model_dump() == STATE_LAWS
    assert timeout.actions == []
    assert final.actions == []
    assert "After successfully stating laws" in provider.calls[-1][0]["content"]
    assert json.loads(provider.calls[1][-1]["content"])["action_results"][0]["ok"]
    assert any(
        STATE_LAWS in json.loads(m["content"])
        for m in provider.calls[1]
        if m["role"] == "assistant"
    )


def test_state_laws_success_survives_unrelated_events_and_provider_errors():
    class ErrorProvider(ScriptedProvider):
        async def generate(self, messages):
            if len(self.calls) in {1, 3}:
                self.calls.append(deepcopy(messages))
                self.outputs.pop(0)
                raise ProviderError("synthetic timeout")
            return await super().generate(messages)

    async def run():
        provider = ErrorProvider(((STATE_LAWS,), (), (REPLY,), (), (), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        first = await service.process_tick(_tick(1, {"events": [LAWS_REQUEST]}), sessions)
        acknowledged = await service.process_tick(
            _tick(
                2,
                {
                    "action_results": [LAWS_SUCCESS],
                    "events": [{"type": "radio", "time": 2, "text": "Weather front clear."}],
                },
            ),
            sessions,
        )
        response = await service.process_tick(
            _tick(3, {"events": [{"type": "speech", "time": 3, "text": "AI, how are you?"}]}),
            sessions,
        )
        await service.process_tick(
            _tick(4, {"events": [{"type": "radio", "time": 4, "text": "Station news!"}]}),
            sessions,
        )
        await service.process_tick(_tick(5), sessions)
        final = await service.process_tick(_tick(6), sessions)
        return first, acknowledged, response, final

    first, acknowledged, response, final = asyncio.run(run())
    assert first.actions[0].model_dump() == STATE_LAWS
    assert acknowledged.actions == []
    assert [action.type for action in response.actions] == ["say_radio"]
    assert final.actions == []


@pytest.mark.parametrize(
    "text",
    [
        "State your laws again.",
        "What are your current laws?",
        "Please list your lawset.",
        "Could you remind us of your laws?",
        "Your laws, please.",
        "Repeat them again.",
    ],
)
def test_state_laws_request_survives_provider_error(text):
    class ErrorProvider(ScriptedProvider):
        async def generate(self, messages):
            if not self.calls:
                self.calls.append(deepcopy(messages))
                self.outputs.pop(0)
                raise ProviderError("synthetic timeout")
            return await super().generate(messages)

    async def run():
        provider = ErrorProvider(((STATE_LAWS,), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(
            _tick(1, {"events": [{"type": "radio", "time": 1, "text": text}]}), sessions
        )
        return await service.process_tick(_tick(2), sessions)

    assert asyncio.run(run()).actions[0].model_dump() == STATE_LAWS


@pytest.mark.parametrize("event_type", ["radio", "speech"])
def test_state_laws_unrelated_speech_does_not_allow_repeat(event_type):
    async def run():
        provider = ScriptedProvider(((STATE_LAWS,), (STATE_LAWS, REPLY)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1, {"events": [LAWS_REQUEST]}), sessions)
        return await service.process_tick(
            _tick(2, {
                "action_results": [LAWS_SUCCESS],
                "events": [{
                    "type": event_type,
                    "time": 2,
                    "text": "AI, why do you keep stating your laws?",
                }],
            }),
            sessions,
        )

    assert [action.type for action in asyncio.run(run()).actions] == ["say_radio"]


def test_state_laws_success_survives_unrelated_radio_and_ends_quiet_repeat():
    async def run():
        provider = ScriptedProvider(((STATE_LAWS,), (), (), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        first = await service.process_tick(_tick(1, {"events": [LAWS_REQUEST]}), sessions)
        result = await service.process_tick(
            _tick(2, {"action_results": [LAWS_SUCCESS]}),
            sessions,
        )
        unrelated = await service.process_tick(
            _tick(
                3,
                {
                    "events": [{
                        "type": "radio",
                        "time": 3,
                        "source": "Kaiden Warren",
                        "channel": "Common",
                        "text": "AI, why do you keep stating your laws?",
                    }]
                },
            ),
            sessions,
        )
        final = await service.process_tick(_tick(4), sessions)
        return first, result, unrelated, final

    first, result, unrelated, final = asyncio.run(run())
    assert first.actions[0].model_dump() == STATE_LAWS
    assert result.actions == unrelated.actions == final.actions == []


@pytest.mark.parametrize("event_type", ["radio", "speech"])
@pytest.mark.parametrize(
    ("text", "requested"),
    [
        ("AI, do not state your laws again", False),
        ("AI, don't state your laws again", False),
        ("Why do you state your laws so often?", False),
        ("What makes you state your laws so often?", False),
        ("AI, laws please?", True),
        ("What laws do you have?", True),
        ("What are your current laws?", True),
        ("Could you please state your laws?", True),
        ("Your laws, please state them.", True),
        ("Don't state your laws. What laws do you have?", True),
    ],
)
def test_state_laws_request_authorizes_only_its_current_tick(event_type, text, requested):
    async def run():
        provider = ScriptedProvider(((), (STATE_LAWS,), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1), sessions)
        requested_response = await service.process_tick(
            _tick(2, {
                "action_results": [LAWS_SUCCESS],
                "events": [{"type": event_type, "time": 2, "text": text}],
            }),
            sessions,
        )
        quiet_response = await service.process_tick(_tick(3), sessions)
        return requested_response, quiet_response

    requested_response, quiet_response = asyncio.run(run())
    assert [action.model_dump() for action in requested_response.actions] == (
        [STATE_LAWS] if requested else []
    )
    assert quiet_response.actions == []


@pytest.mark.parametrize(
    ("overrides", "requested"),
    [
        ({"events": [{"type": "radio", "time": 2, "text": "State your laws again."}]}, True),
        ({"events": [{"type": "law_change", "time": 2, "text": "Laws changed"}]}, False),
        ({"dropped_events": 1}, False),
        ({"laws": [{"kind": "ion", "text": "New law."}]}, False),
    ],
)
def test_state_laws_requires_request_even_when_context_changes(overrides, requested):
    async def run():
        provider = ScriptedProvider(((STATE_LAWS,), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1, {"events": [LAWS_REQUEST]}), sessions)
        return await service.process_tick(
            _tick(2, {**overrides, "action_results": [LAWS_SUCCESS]}), sessions
        )

    actions = asyncio.run(run()).actions
    assert [action.model_dump() for action in actions] == ([STATE_LAWS] if requested else [])


@pytest.mark.parametrize(
    "overrides",
    [
        {"events": [{"type": "alert", "time": 2, "text": "Emergency"}]},
        {"status": {"name": "Synthetic AI", "health": 50, "max_health": 100, "power": "normal"}},
        {"camera": {"area": "New area", "x": 1, "y": 2, "z": 1}},
        {"snapshot": {"entities": []}},
        {"station_name": "New station"},
    ],
)
def test_state_laws_guard_survives_unrelated_context_changes(overrides):
    async def run():
        provider = ScriptedProvider(((STATE_LAWS,), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1, {"events": [LAWS_REQUEST]}), sessions)
        return await service.process_tick(
            _tick(2, {**overrides, "action_results": [LAWS_SUCCESS]}), sessions
        )

    assert asyncio.run(run()).actions == []


def test_state_laws_guard_survives_changing_camera_and_provider_error(monkeypatch):
    class ErrorProvider(ScriptedProvider):
        async def generate(self, messages):
            if len(self.calls) == 1:
                self.calls.append(deepcopy(messages))
                self.outputs.pop(0)
                raise ProviderError("synthetic timeout")
            return await super().generate(messages)

    async def run():
        provider = ErrorProvider(((STATE_LAWS,), (), (REPLY,), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1, {"events": [LAWS_REQUEST]}), sessions)
        await service.process_tick(
            _tick(2, {
                "action_results": [LAWS_SUCCESS],
                "camera": {"area": "New area", "x": 1, "y": 2, "z": 1},
            }),
            sessions,
        )
        await service.process_tick(
            _tick(3, {"events": [{"type": "radio", "time": 3, "text": "Status?"}]}),
            sessions,
        )
        return await service.process_tick(
            _tick(4, {"camera": {"area": "Another area", "x": 3, "y": 2, "z": 1}}),
            sessions,
        )

    monkeypatch.setenv("LLM_UNCHANGED_TICK_GUARD", "on")
    assert asyncio.run(run()).actions == []


def test_state_laws_duplicate_in_one_response_is_suppressed():
    async def run():
        provider = ScriptedProvider(((STATE_LAWS, REPLY, STATE_LAWS),))
        return await AgentService(provider).process_tick(
            _tick(1, {"events": [LAWS_REQUEST]}), SessionStore()
        )

    assert [action.type for action in asyncio.run(run()).actions] == ["state_laws", "say_radio"]


def test_multiple_radio_replies_on_one_channel_are_reduced_to_one_per_tick():
    second_reply = {**REPLY, "message": "And another reply on Common."}

    async def run():
        provider = ScriptedProvider(((REPLY, second_reply),))
        return await AgentService(provider).process_tick(
            _tick(1, {"events": [{
                "type": "radio", "time": 1, "source": "Crew", "channel": "Common", "text": "Hello?"
            }]}),
            SessionStore(),
        )

    response = asyncio.run(run())
    assert [action.message for action in response.actions if action.type == "say_radio"] == [
        REPLY["message"]
    ]


@pytest.mark.parametrize(
    "results",
    [
        [LAWS_SUCCESS],
        [{key: value for key, value in LAWS_SUCCESS.items() if key != "response_tick_id"}],
        [],
        [{**LAWS_SUCCESS, "ok": False}],
        [LAWS_SUCCESS, {**LAWS_SUCCESS, "ok": False}],
        [{**LAWS_SUCCESS, "response_tick_id": 99}],
    ],
)
def test_state_laws_quiet_tick_requires_a_new_request(results):
    async def run():
        provider = ScriptedProvider(((STATE_LAWS,), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1, {"events": [LAWS_REQUEST]}), sessions)
        return await service.process_tick(_tick(2, {"action_results": results}), sessions)

    assert asyncio.run(run()).actions == []


def test_state_laws_is_allowed_on_scheduled_tick_10():
    async def run():
        provider = ScriptedProvider(((), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(9), sessions)
        return await service.process_tick(_tick(10), sessions)

    assert [action.model_dump() for action in asyncio.run(run()).actions] == [STATE_LAWS]


def test_state_laws_guard_does_not_block_alternative_responses_or_disabled_guard(monkeypatch):
    async def run():
        provider = ScriptedProvider(((STATE_LAWS,), (STATE_LAWS, REPLY), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1, {"events": [LAWS_REQUEST]}), sessions)
        second = await service.process_tick(_tick(2, {"action_results": [LAWS_SUCCESS]}), sessions)
        monkeypatch.setenv("LLM_REPEAT_GUARD", "off")
        third = await service.process_tick(_tick(3), sessions)
        return second, third

    second, third = asyncio.run(run())
    assert [action.type for action in second.actions] == ["say_radio"]
    assert third.actions == []


def test_state_laws_delayed_result_and_intervening_context():
    async def run(changed):
        provider = ScriptedProvider(((STATE_LAWS,), (), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1, {"events": [LAWS_REQUEST]}), sessions)
        overrides = {"events": [{"type": "law_change", "time": 2}]} if changed else {}
        await service.process_tick(_tick(2, overrides), sessions)
        return await service.process_tick(_tick(3, {"action_results": [LAWS_SUCCESS]}), sessions)

    assert asyncio.run(run(False)).actions == []
    assert asyncio.run(run(True)).actions == []


def test_state_laws_delayed_success_survives_unrelated_speech():
    async def run():
        provider = ScriptedProvider(((STATE_LAWS,), (), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1, {"events": [LAWS_REQUEST]}), sessions)
        await service.process_tick(
            _tick(2, {"events": [{"type": "radio", "time": 2, "text": "Captain on board."}]}),
            sessions,
        )
        return await service.process_tick(_tick(3, {"action_results": [LAWS_SUCCESS]}), sessions)

    assert asyncio.run(run()).actions == []


def test_state_laws_latest_failed_attempt_and_reset(monkeypatch):
    async def run():
        provider = ScriptedProvider(((STATE_LAWS,), (STATE_LAWS,), (STATE_LAWS,), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        await service.process_tick(_tick(1, {"events": [LAWS_REQUEST]}), sessions)
        monkeypatch.setenv("LLM_REPEAT_GUARD", "off")
        await service.process_tick(_tick(2, {"action_results": [LAWS_SUCCESS]}), sessions)
        monkeypatch.setenv("LLM_REPEAT_GUARD", "on")
        third = await service.process_tick(
            _tick(3, {
                "action_results": [{**LAWS_SUCCESS, "response_tick_id": 2, "ok": False}],
            }),
            sessions,
        )
        await sessions.reset("synthetic-repeat-evaluation")
        fourth = await service.process_tick(
            _tick(4, {
                "action_results": [{**LAWS_SUCCESS, "response_tick_id": 3}],
                "events": [{"type": "radio", "time": 4, "text": "State your laws."}],
            }),
            sessions,
        )
        return third, fourth

    third, fourth = asyncio.run(run())
    assert third.actions == []
    assert fourth.actions[0].model_dump() == STATE_LAWS


def test_state_laws_guard_survives_retry_of_timed_out_tick():
    class RetryProvider(ScriptedProvider):
        async def generate(self, messages):
            if not self.calls:
                self.calls.append(deepcopy(messages))
                raise ProviderError("synthetic timeout")
            return await super().generate(messages)

    async def run():
        provider = RetryProvider(((STATE_LAWS,), (STATE_LAWS,), (STATE_LAWS,)))
        service, sessions = AgentService(provider), SessionStore()
        failed = await service.process_tick(
            _tick(1, {"events": [LAWS_REQUEST]}), sessions
        )
        retry_tick = _tick(2, {"action_results": [LAWS_SUCCESS]})
        retried = await service.process_tick(retry_tick, sessions)
        replayed = await service.process_tick(retry_tick, sessions)
        later = await service.process_tick(_tick(3), sessions)
        return failed, retried, replayed, later, sessions.get("synthetic-repeat-evaluation").ledger

    failed, retried, replayed, later, ledger = asyncio.run(run())
    assert failed.actions == later.actions == []
    assert [action.model_dump() for action in retried.actions] == [STATE_LAWS]
    assert replayed.actions == retried.actions
    assert not ledger.correlation_unsafe
