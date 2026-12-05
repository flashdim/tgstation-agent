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
from app.provider import GeminiLiveProvider, OpenAICompatibleProvider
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


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda scenario: scenario.name)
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


@pytest.mark.xfail(
    strict=False,
    reason="Current service forwards a repeated provider action; issue #90 owns mitigation policy.",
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
