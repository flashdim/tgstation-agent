"""Opt-in synthetic comparison of Gemini chat completions and the Gemini Live API."""

import asyncio
import json
import os
import time
from contextlib import suppress
from urllib.parse import urlsplit

import pytest
from google.genai.errors import APIError as GeminiAPIError
from pydantic import TypeAdapter, ValidationError

from app.protocol import MAX_ACTIONS, Action, TickRequest, TickResponse
from app.provider import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    OpenAICompatibleProvider,
    ProviderError,
    _function_tools,
    duration_from_environment,
)
from app.service import AgentService

_ACTION_ADAPTER = TypeAdapter(Action)


def _validated_live_actions(function_calls):
    if len(function_calls) > MAX_ACTIONS:
        raise ProviderError("Live API returned more actions than the protocol allows")

    actions = []
    try:
        for function_call in function_calls:
            action = _ACTION_ADAPTER.validate_python(function_call.args)
            if action.type != function_call.name:
                raise ProviderError("Live tool name does not match action type")
            actions.append(action)
        TickResponse(version=1, tick_id=1, actions=actions)
    except ValidationError as exc:
        raise ProviderError("Live API returned invalid tool arguments") from exc
    return actions


def test_live_actions_are_validated_before_they_are_reported():
    class FunctionCall:
        def __init__(self):
            self.name = "say_radio"
            self.args = {"type": "say_radio", "channel": "Common", "message": "Hello."}

    actions = _validated_live_actions([FunctionCall()])

    assert len(actions) == 1
    assert actions[0].type == "say_radio"
    assert actions[0].channel == "Common"


def test_live_action_name_must_match_the_validated_type():
    class FunctionCall:
        def __init__(self):
            self.name = "ai_announcement"
            self.args = {"type": "say_radio", "channel": "Common", "message": "Hello."}

    with pytest.raises(ProviderError, match="does not match"):
        _validated_live_actions([FunctionCall()])


@pytest.mark.skipif(
    os.getenv("TGAGENT_LIVE_COMPARE") != "1",
    reason="set TGAGENT_LIVE_COMPARE=1 to run the synthetic Gemini comparison",
)
def test_gemini_live_api_comparison(monkeypatch, capsys):
    from google import genai

    api_key = os.getenv("LLM_API_KEY")
    live_model = os.getenv("GEMINI_LIVE_MODEL")
    assert api_key, "LLM_API_KEY must be configured"
    assert live_model, "GEMINI_LIVE_MODEL must identify an available Live API model"

    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL)
    if urlsplit(base_url).hostname != "generativelanguage.googleapis.com":
        pytest.fail("The comparison requires the Gemini Developer API endpoint")

    chat_model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    timeout = duration_from_environment("LLM_TIMEOUT_SECONDS", 9.0)
    deadline = duration_from_environment("LLM_DEADLINE_SECONDS", 10.0)
    assert timeout < deadline, "LLM_TIMEOUT_SECONDS must be shorter than LLM_DEADLINE_SECONDS"
    repeats = int(os.getenv("TGAGENT_COMPARE_REPEATS", "3"))
    assert 1 <= repeats <= 5, "TGAGENT_COMPARE_REPEATS must be between 1 and 5"

    monkeypatch.setenv("LLM_DIAGNOSTICS", "off")
    provider = OpenAICompatibleProvider(
        base_url=base_url,
        model=chat_model,
        api_key=api_key,
        timeout_seconds=timeout,
        fallback_model=None,
    )
    payload = TickRequest.model_validate(
        {
            "version": 1,
            "tick_id": 1,
            "round_id": "synthetic-live-comparison",
            "laws": [{"kind": "inherent", "number": 1, "text": "Assist the crew."}],
            "status": {"name": "AI", "health": 100, "max_health": 100, "power": "normal"},
            "camera": {"area": "Bridge", "x": 1, "y": 2, "z": 3},
            "events": [
                {
                    "type": "radio",
                    "time": 1,
                    "source": "Synthetic captain",
                    "channel": "Common",
                    "text": "Please say hello on the Common radio channel.",
                }
            ],
        }
    )
    message_builder = AgentService(provider)
    messages = [
        {"role": "system", "content": message_builder._system_message(payload)},
        {"role": "user", "content": message_builder._user_message(payload)},
    ]
    function_declarations = [
        {key: value for key, value in tool["function"].items() if key != "strict"}
        for tool in _function_tools()
    ]

    async def run_attempts():
        results = []
        try:
            async with genai.Client(api_key=api_key).aio as live_client:
                for attempt in range(1, repeats + 1):
                    for provider_name, model in (
                        ("chat_completions", chat_model),
                        ("live_api", live_model),
                    ):
                        started = time.monotonic()
                        outcome = "success"
                        action_count = 0
                        error_type = None
                        try:
                            if provider_name == "chat_completions":
                                async with asyncio.timeout(timeout):
                                    actions = await provider.generate(messages)
                            else:
                                async with asyncio.timeout(timeout):
                                    async with live_client.live.connect(
                                        model=live_model,
                                        config={
                                            "response_modalities": ["TEXT"],
                                            "system_instruction": messages[0]["content"],
                                            "tools": [
                                                {"function_declarations": function_declarations}
                                            ],
                                        },
                                    ) as session:
                                        await session.send_client_content(
                                            turns={
                                                "role": "user",
                                                "parts": [{"text": messages[1]["content"]}],
                                            },
                                            turn_complete=True,
                                        )
                                        calls = []
                                        async for response in session.receive():
                                            if response.tool_call:
                                                calls.extend(response.tool_call.function_calls or [])
                                                break
                                            if (
                                                response.server_content
                                                and response.server_content.turn_complete
                                            ):
                                                break
                                        actions = _validated_live_actions(calls)
                            action_count = len(actions)
                            if not actions:
                                outcome = "no_validated_actions"
                        except (GeminiAPIError, ProviderError, TimeoutError, ValueError) as exc:
                            outcome = "error"
                            error_type = type(exc).__name__

                        result = {
                            "attempt": attempt,
                            "provider": provider_name,
                            "model": model,
                            "outcome": outcome,
                            "elapsed_ms": round((time.monotonic() - started) * 1000, 2),
                            "validated_actions": action_count,
                        }
                        if error_type:
                            result["error_type"] = error_type
                        results.append(result)
                        print(json.dumps(result, separators=(",", ":")))
        except (GeminiAPIError, TimeoutError, ValueError) as exc:
            result = {
                "attempt": "setup",
                "provider": "live_api",
                "model": live_model,
                "outcome": "error",
                "error_type": type(exc).__name__,
                "validated_actions": 0,
            }
            results.append(result)
            print(json.dumps(result, separators=(",", ":")))
        finally:
            with suppress(Exception):
                await provider.client.close()
        return results

    results = asyncio.run(run_attempts())
    assert all(
        result["outcome"] == "success" and result["validated_actions"] > 0
        for result in results
    ), results
    assert api_key not in capsys.readouterr().out
