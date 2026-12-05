"""Opt-in synthetic comparison of Gemini chat completions and the Gemini Live API."""

import asyncio
import json
import os
import re
import time
from contextlib import suppress
from urllib.parse import urlsplit

import pytest
from google.genai.errors import APIError as GeminiAPIError
from openai import APIError
from pydantic import TypeAdapter, ValidationError
from websockets.exceptions import WebSocketException

from app import diagnostics
from app.personality import profile_for_round
from app.protocol import MAX_ACTIONS, Action, TickRequest, TickResponse
from app.provider import (
    DEFAULT_BASE_URL,
    OpenAICompatibleProvider,
    ProviderError,
    _function_tools,
    duration_from_environment,
)
from app.service import AgentService

_ACTION_ADAPTER = TypeAdapter(Action)
_MAX_TRANSCRIPTION_CHARS = 2048
_LIVE_SCHEMA_KEYS = {
    "description",
    "enum",
    "format",
    "items",
    "maxItems",
    "maxLength",
    "maximum",
    "minItems",
    "minLength",
    "minimum",
    "nullable",
    "properties",
    "required",
    "type",
}
_UNSUPPORTED_LIVE_SCHEMA_KEYS = {"$defs", "$ref", "allOf", "anyOf", "oneOf"}
_ERROR_FIELD = re.compile(r"\bat '((?:setup|client_content|realtime_input)[\w.\[\]]{0,160})'")
_ERROR_FIELD_PATH = re.compile(r"(?:setup|client_content|realtime_input)[\w.\[\]]{0,160}")


def _live_client(api_key):
    from google import genai

    return genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})


def _live_function_declarations():
    return [
        {
            "name": tool["function"]["name"],
            "description": tool["function"]["description"],
            "parameters": _live_schema(tool["function"]["parameters"]),
        }
        for tool in _function_tools()
    ]


def _live_schema(schema):
    unsupported = _UNSUPPORTED_LIVE_SCHEMA_KEYS.intersection(schema)
    if unsupported:
        raise ValueError(f"unsupported Live schema keywords: {sorted(unsupported)}")
    result = {key: value for key, value in schema.items() if key in _LIVE_SCHEMA_KEYS}
    if "properties" in result:
        result["properties"] = {
            name: _live_schema(value) for name, value in result["properties"].items()
        }
    if "items" in result:
        result["items"] = _live_schema(result["items"])
    return result


def _live_config(system_message):
    return {
        "response_modalities": ["AUDIO"],
        "output_audio_transcription": {},
        "system_instruction": system_message,
        "tools": [{"function_declarations": _live_function_declarations()}],
    }


def _safe_transcription(transcription, api_key):
    return diagnostics.sanitize(transcription, extra_secrets=(api_key,))[:_MAX_TRANSCRIPTION_CHARS]


async def _read_live_response(session, *, extra_chars=0):
    calls = []
    transcription = ""
    limit = _MAX_TRANSCRIPTION_CHARS + extra_chars
    async for response in session.receive():
        if response.server_content:
            output = response.server_content.output_transcription
            if output and output.text:
                transcription += output.text[: limit - len(transcription)]
        if response.tool_call:
            calls.extend(response.tool_call.function_calls or [])
            break
        if response.server_content and response.server_content.turn_complete:
            break
    return calls, transcription


def _status_code(error):
    for value in (
        getattr(error, "status_code", None),
        getattr(error, "code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        if isinstance(value, int) and 100 <= value <= 599:
            return value
    return None


def _websocket_close_code(error):
    if isinstance(error, GeminiAPIError):
        value = error.code
    else:
        value = getattr(getattr(error, "rcvd", None), "code", None)
    if isinstance(value, int) and 1000 <= value <= 4999:
        return value
    return None


def _websocket_error_field(error, secrets=()):
    if isinstance(error, GeminiAPIError):
        reason = error.message if isinstance(error.message, str) else str(error)
    else:
        reason = getattr(getattr(error, "rcvd", None), "reason", "")
    match = _ERROR_FIELD.search(reason or "")
    if not match:
        return None
    field = match.group(1)
    if diagnostics.sanitize(field, extra_secrets=tuple(secrets)) != field:
        return None
    return field if _ERROR_FIELD_PATH.fullmatch(field) else None


def _is_gemini_https_endpoint(base_url):
    try:
        parts = urlsplit(base_url)
    except ValueError:
        return False
    return (
        parts.scheme == "https"
        and parts.hostname == "generativelanguage.googleapis.com"
        and parts.username is None
        and parts.password is None
        and not parts.query
        and not parts.fragment
    )


class _ComparisonProvider(OpenAICompatibleProvider):
    last_error_status = None

    async def _complete(self, model, messages):
        try:
            return await super()._complete(model, messages)
        except APIError as exc:
            self.last_error_status = _status_code(exc)
            raise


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


def test_generated_action_tools_are_accepted_by_the_live_sdk():
    from google.genai import types

    config = types.LiveConnectConfig.model_validate(_live_config("Follow the laws."))

    assert len(config.tools[0].function_declarations) == len(_function_tools())
    assert config.response_modalities == [types.Modality.AUDIO]
    assert config.output_audio_transcription is not None


def test_live_declarations_strip_openai_only_schema_keywords():
    declarations = _live_function_declarations()
    encoded = json.dumps(declarations)

    for keyword in ("additionalProperties", "strict", "title", "$schema", "default"):
        assert f'"{keyword}"' not in encoded
    parameters = declarations[0]["parameters"]
    assert parameters["required"]
    assert parameters["properties"]["type"]["enum"] == [declarations[0]["name"]]


def test_live_schema_rejects_unsupported_composition():
    with pytest.raises(ValueError, match=r"\$ref"):
        _live_schema({"type": "object", "properties": {"x": {"$ref": "#/$defs/X"}}})


def test_live_response_collects_transcription_without_fabricating_actions():
    from google.genai import types

    class Session:
        async def receive(self):
            yield types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    output_transcription=types.Transcription(text="Hello ")
                )
            )
            yield types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    output_transcription=types.Transcription(text="crew."), turn_complete=True
                )
            )

    calls, transcription = asyncio.run(_read_live_response(Session()))
    assert transcription == "Hello crew."
    assert _validated_live_actions(calls) == []


def test_live_response_accepts_validated_tool_calls():
    from google.genai import types

    class Session:
        async def receive(self):
            yield types.LiveServerMessage(
                tool_call=types.LiveServerToolCall(
                    function_calls=[
                        types.FunctionCall(
                            name="say_radio",
                            args={"type": "say_radio", "channel": "Common", "message": "Hello."},
                        )
                    ]
                )
            )

    calls, transcription = asyncio.run(_read_live_response(Session()))
    assert transcription == ""
    assert _validated_live_actions(calls)[0].type == "say_radio"


def test_live_response_handles_transcription_and_tool_call_in_same_message():
    from google.genai import types

    class Session:
        async def receive(self):
            yield types.LiveServerMessage(
                server_content=types.LiveServerContent(
                    output_transcription=types.Transcription(text="Hello."), turn_complete=True
                ),
                tool_call=types.LiveServerToolCall(
                    function_calls=[
                        types.FunctionCall(
                            name="say_radio",
                            args={"type": "say_radio", "channel": "Common", "message": "Hello."},
                        )
                    ]
                ),
            )

    calls, transcription = asyncio.run(_read_live_response(Session()))
    assert transcription == "Hello."
    assert _validated_live_actions(calls)[0].type == "say_radio"


def test_transcription_is_bounded_and_redacts_a_key_at_the_boundary():
    key = "test-key"
    text = "a" * (_MAX_TRANSCRIPTION_CHARS - 3) + key
    result = _safe_transcription(text, key)
    assert len(result) <= _MAX_TRANSCRIPTION_CHARS
    assert key not in result
    assert result.endswith("[RE")


def test_live_client_uses_v1beta(monkeypatch):
    from google import genai

    calls = []

    def create_client(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(genai, "Client", create_client)
    _live_client("test-key")
    assert calls == [{"api_key": "test-key", "http_options": {"api_version": "v1beta"}}]


def test_websocket_http_status_is_reported():
    from websockets.datastructures import Headers
    from websockets.exceptions import InvalidStatus
    from websockets.http11 import Response

    assert _status_code(InvalidStatus(Response(404, "Not Found", Headers()))) == 404


def test_websocket_close_code_is_reported_without_reason():
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    assert _websocket_close_code(ConnectionClosedError(Close(1008, "private"), None)) == 1008
    assert _websocket_close_code(GeminiAPIError(1008, "private")) == 1008
    assert _websocket_error_field(GeminiAPIError(1008, "private")) is None


def test_websocket_error_field_reports_only_the_request_field_path():
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    reason = (
        "Invalid JSON payload received. Unknown name \"additionalProperties\" at "
        "'setup.tools[0].function_declarations[0].parameters': Cannot find field. secret-text"
    )
    expected = "setup.tools[0].function_declarations[0].parameters"
    assert _websocket_error_field(ConnectionClosedError(Close(1007, reason), None)) == expected
    assert _websocket_error_field(GeminiAPIError(1007, {"error": {"message": reason}})) == expected
    assert _websocket_error_field(GeminiAPIError(1007, "at 'other.secret-text'")) is None
    assert (
        _websocket_error_field(
            GeminiAPIError(1007, "at 'setup.model_key123'"), secrets=("key123",)
        )
        is None
    )


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://generativelanguage.googleapis.com/v1beta/openai/", True),
        ("http://generativelanguage.googleapis.com/v1beta/openai/", False),
        ("https://example.com/v1beta/openai/", False),
        ("https://user@generativelanguage.googleapis.com/v1beta/openai/", False),
    ],
)
def test_comparison_requires_credential_safe_gemini_https_endpoint(base_url, expected):
    assert _is_gemini_https_endpoint(base_url) is expected


@pytest.mark.skipif(
    os.getenv("TGAGENT_LIVE_COMPARE") != "1",
    reason="set TGAGENT_LIVE_COMPARE=1 to run the synthetic Gemini comparison",
)
def test_gemini_live_api_comparison(monkeypatch, capsys):
    api_key = os.getenv("LLM_API_KEY")
    live_model = os.getenv("GEMINI_LIVE_MODEL")
    assert api_key, "LLM_API_KEY must be configured"
    assert live_model, "GEMINI_LIVE_MODEL must identify an available Live API model"

    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL)
    if not _is_gemini_https_endpoint(base_url):
        pytest.fail("The comparison requires the credential-free Gemini Developer API HTTPS URL")

    chat_model = os.getenv("TGAGENT_COMPARE_CHAT_MODEL")
    assert chat_model, "TGAGENT_COMPARE_CHAT_MODEL must identify an available chat model"
    timeout = duration_from_environment("LLM_TIMEOUT_SECONDS", 9.0)
    deadline = duration_from_environment("LLM_DEADLINE_SECONDS", 10.0)
    assert timeout < deadline, "LLM_TIMEOUT_SECONDS must be shorter than LLM_DEADLINE_SECONDS"
    repeats = int(os.getenv("TGAGENT_COMPARE_REPEATS", "3"))
    assert 1 <= repeats <= 5, "TGAGENT_COMPARE_REPEATS must be between 1 and 5"

    monkeypatch.setenv("LLM_DIAGNOSTICS", "off")
    provider = _ComparisonProvider(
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
        {
            "role": "system",
            "content": message_builder._system_message(
                payload, profile_for_round(b"live-comparison", payload.round_id)
            ),
        },
        {"role": "user", "content": message_builder._user_message(payload)},
    ]
    async def run_attempts():
        results = []
        try:
            async with _live_client(api_key).aio as live_client:
                for attempt in range(1, repeats + 1):
                    for provider_name, model in (
                        ("chat_completions", chat_model),
                        ("live_api", live_model),
                    ):
                        started = time.monotonic()
                        outcome = "success"
                        action_count = 0
                        error_type = None
                        status_code = None
                        close_code = None
                        error_field = None
                        connect_ms = None
                        transcription = ""
                        try:
                            if provider_name == "chat_completions":
                                provider.last_error_status = None
                                async with asyncio.timeout(timeout):
                                    actions = await provider.generate(messages)
                            else:
                                async with asyncio.timeout(timeout):
                                    async with live_client.live.connect(
                                        model=live_model,
                                        config=_live_config(messages[0]["content"]),
                                    ) as session:
                                        connect_ms = round(
                                            (time.monotonic() - started) * 1000, 2
                                        )
                                        await session.send_client_content(
                                            turns={
                                                "role": "user",
                                                "parts": [{"text": messages[1]["content"]}],
                                            },
                                            turn_complete=True,
                                        )
                                        calls, transcription = await _read_live_response(
                                            session,
                                            extra_chars=12 * max(
                                                len(api_key),
                                                len(os.getenv("AGENT_TOKEN", "")),
                                                len(os.getenv("LLM_API_KEY", "")),
                                            ),
                                        )
                                        actions = _validated_live_actions(calls)
                            action_count = len(actions)
                            if not actions:
                                outcome = (
                                    "transcription_only"
                                    if transcription.strip()
                                    else "no_validated_actions"
                                )
                        except (
                            GeminiAPIError,
                            ProviderError,
                            TimeoutError,
                            ValueError,
                            WebSocketException,
                            OSError,
                        ) as exc:
                            outcome = "error"
                            error_type = type(exc).__name__
                            status_code = (
                                provider.last_error_status
                                if provider_name == "chat_completions"
                                else _status_code(exc)
                            )
                            close_code = _websocket_close_code(exc)
                            error_field = _websocket_error_field(exc, (api_key,))

                        result = {
                            "attempt": attempt,
                            "provider": provider_name,
                            "model": model,
                            "outcome": outcome,
                            "elapsed_ms": round((time.monotonic() - started) * 1000, 2),
                            "validated_actions": action_count,
                        }
                        if connect_ms is not None:
                            result["connect_ms"] = connect_ms
                        if error_type:
                            result["error_type"] = error_type
                        if status_code is not None:
                            result["status"] = status_code
                        if close_code is not None:
                            result["websocket_close_code"] = close_code
                        if error_field:
                            result["error_field"] = error_field
                        if transcription:
                            result["transcription"] = _safe_transcription(transcription, api_key)
                        results.append(result)
                        print(json.dumps(result, separators=(",", ":")))
        except (GeminiAPIError, TimeoutError, ValueError, WebSocketException, OSError) as exc:
            result = {
                "attempt": "setup",
                "provider": "live_api",
                "model": live_model,
                "outcome": "error",
                "error_type": type(exc).__name__,
                "validated_actions": 0,
            }
            status_code = _status_code(exc)
            if status_code is not None:
                result["status"] = status_code
            close_code = _websocket_close_code(exc)
            if close_code is not None:
                result["websocket_close_code"] = close_code
            error_field = _websocket_error_field(exc, (api_key,))
            if error_field:
                result["error_field"] = error_field
            results.append(result)
            print(json.dumps(result, separators=(",", ":")))
        finally:
            with suppress(Exception):
                await provider.client.close()
        return results

    results = asyncio.run(run_attempts())
    output = capsys.readouterr().out
    if api_key in output:
        pytest.fail("comparison output contained a credential and was suppressed", pytrace=False)
    print(output, end="")
    assert all(
        result["outcome"] == "success" and result["validated_actions"] > 0
        for result in results
    ), "one or more comparison attempts failed; see results above"
