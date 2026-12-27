import asyncio
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from pydantic import TypeAdapter

from app.protocol import Action
from app.provider import (
    DEFAULT_MODEL,
    RETRY_TIMEOUT_RESERVE_SECONDS,
    GeminiLiveProvider,
    OpenAICompatibleProvider,
    ProviderConfigurationError,
    ProviderError,
    ProviderTimeoutError,
    ToolAction,
    _function_tools,
    _live_function_declarations,
)

PROTOCOL_DOC = Path(__file__).resolve().parents[2] / "docs" / "protocol.md"


def test_function_tools_cover_all_protocol_action_types():
    tools = _function_tools()
    names = {tool["function"]["name"] for tool in tools}
    schema = TypeAdapter(ToolAction).json_schema()
    expected = {
        definition["properties"]["type"]["const"] for definition in schema["$defs"].values()
    }

    assert names == expected
    assert all(tool["function"]["strict"] for tool in tools)


def test_state_laws_tool_guidance_is_shared_by_providers():
    function = next(
        tool["function"] for tool in _function_tools() if tool["function"]["name"] == "state_laws"
    )
    live = next(tool for tool in _live_function_declarations() if tool["name"] == "state_laws")

    assert "current laws and settings" in function["description"]
    assert "Provide no law text" in function["description"]
    assert live["description"] == function["description"]
    assert set(function["parameters"]["properties"]) == {"type"}
    assert set(live["parameters"]["properties"]) == {"type"}


def test_crew_manifest_tool_guidance_is_shared_by_providers():
    function = next(
        tool["function"] for tool in _function_tools() if tool["function"]["name"] == "crew_manifest"
    )
    live = next(tool for tool in _live_function_declarations() if tool["name"] == "crew_manifest")

    assert "current in-game Crew Manifest UI data" in function["description"]
    assert "later tick's action_results" in function["description"]
    assert live["description"] == function["description"]
    assert set(function["parameters"]["properties"]) == {"type"}


def test_crew_monitor_tool_guidance_is_shared_by_providers():
    function = next(
        tool["function"] for tool in _function_tools() if tool["function"]["name"] == "crew_monitor"
    )
    live = next(tool for tool in _live_function_declarations() if tool["name"] == "crew_monitor")

    assert "AI suit-sensor crew monitor data" in function["description"]
    assert "sensor mode" in function["description"]
    assert "later tick's action_results" in function["description"]
    assert live["description"] == function["description"]
    assert set(function["parameters"]["properties"]) == {"type"}


def test_alert_list_tool_guidance_is_shared_by_providers():
    function = next(
        tool["function"] for tool in _function_tools() if tool["function"]["name"] == "alert_list"
    )
    live = next(tool for tool in _live_function_declarations() if tool["name"] == "alert_list")

    assert "current AI alert list" in function["description"]
    assert "linked camera refs" in function["description"]
    assert "later tick's action_results" in function["description"]
    assert live["description"] == function["description"]
    assert set(function["parameters"]["properties"]) == {"type"}


def test_toggle_camera_light_tool_is_shared_by_providers():
    function = next(
        tool["function"]
        for tool in _function_tools()
        if tool["function"]["name"] == "toggle_camera_light"
    )
    live = next(
        tool for tool in _live_function_declarations() if tool["name"] == "toggle_camera_light"
    )

    assert "camera lights" in function["description"]
    assert live["description"] == function["description"]
    assert set(function["parameters"]["properties"]) == {"type"}
    assert set(live["parameters"]["properties"]) == {"type"}


def test_toggle_sensors_tool_is_shared_by_providers():
    function = next(
        tool["function"]
        for tool in _function_tools()
        if tool["function"]["name"] == "toggle_sensors"
    )
    live = next(
        tool for tool in _live_function_declarations() if tool["name"] == "toggle_sensors"
    )

    assert "sensor augmentation overlay" in function["description"]
    assert "silicon HUDs" in function["description"]
    assert live["description"] == function["description"]
    assert set(function["parameters"]["properties"]) == {"type"}
    assert set(live["parameters"]["properties"]) == {"type"}


def test_other_action_tools_have_specific_guidance_shared_by_providers():
    tools = {tool["function"]["name"]: tool["function"] for tool in _function_tools()}
    live = {tool["name"]: tool for tool in _live_function_declarations()}
    expected_guidance = {
        "ai_announcement": "global rate limit",
        "pda_message": "current messenger-network target_ref",
        "track_mob": "living character",
        "toggle_door_open": "confirm the new state",
        "toggle_door_bolt": "lock only",
        "set_door_electrified": "true to electrify, false to de-electrify",
    }

    for name, guidance in expected_guidance.items():
        assert guidance in tools[name]["description"]
        assert live[name]["description"] == tools[name]["description"]


def test_protocol_document_action_table_matches_generated_tool_schema():
    protocol = PROTOCOL_DOC.read_text()
    response_section = protocol.split("## Tick response", maxsplit=1)[1].split(
        "## Validation duty", maxsplit=1
    )[0]
    documented = {
        action
        for action in re.findall(r"^\| `([a-z][a-z0-9_]*)` \|", response_section, re.MULTILINE)
        if action != "type"
    }

    tools = _function_tools()
    generated = {tool["function"]["name"] for tool in tools}
    schema = TypeAdapter(Action).json_schema()
    protocol_actions = {
        definition["properties"]["type"]["const"] for definition in schema["$defs"].values()
    }

    assert documented == protocol_actions == generated


def test_provider_requires_model_name():
    with pytest.raises(ProviderConfigurationError):
        OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="")


def test_provider_validates_tool_call_arguments():
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    provider.client.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        tool_calls=[
                            SimpleNamespace(
                                function=SimpleNamespace(
                                    name="say_radio",
                                    arguments='{"type":"say_radio","channel":"Command","message":"Hello"}',
                                )
                            )
                        ]
                    )
                )
            ]
        )
    )

    actions = asyncio.run(provider.generate([{"role": "user", "content": "Say hello"}]))

    assert len(actions) == 1
    assert actions[0].type == "say_radio"


def test_provider_accepts_state_laws_tool_call():
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    provider.client.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[
                SimpleNamespace(function=SimpleNamespace(
                    name="state_laws", arguments='{"type":"state_laws"}'
                ))
            ]))]
        )
    )
    actions = asyncio.run(provider.generate([{"role": "user", "content": "State your laws"}]))
    assert [action.model_dump() for action in actions] == [{"type": "state_laws"}]


def test_text_only_reply_is_a_provider_error_but_empty_turn_is_allowed(monkeypatch, capsys):
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    provider = OpenAICompatibleProvider(base_url="http://localhost/v1", model="test-model")
    provider.client.chat.completions.create = AsyncMock(side_effect=[
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            tool_calls=[], content="private conversational reply",
        ))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            tool_calls=[], content=None,
        ))]),
    ])
    with pytest.raises(ProviderError, match="native output"):
        asyncio.run(provider.generate([{"role": "user", "content": "Hello"}]))
    assert asyncio.run(provider.generate([{"role": "user", "content": "No new events"}])) == []
    output = capsys.readouterr().out
    assert 'provider.output provider="openai_compatible" result="native_output"' in output
    assert "private conversational reply" not in output


@pytest.mark.parametrize("log_level", ["INFO", "DEBUG"])
def test_refusal_only_reply_is_a_provider_error_without_logging_text(monkeypatch, capsys, log_level):
    monkeypatch.setenv("LOG_LEVEL", log_level)
    provider = OpenAICompatibleProvider(base_url="http://localhost/v1", model="test-model")
    message = SimpleNamespace(tool_calls=[], content=None, refusal="private refusal")
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        model_dump=lambda **kwargs: {"choices": [{"message": {
            "content": None, "refusal": message.refusal, "tool_calls": [],
        }}]},
    )
    provider.client.chat.completions.create = AsyncMock(return_value=completion)
    with pytest.raises(ProviderError, match="native output"):
        asyncio.run(provider.generate([{"role": "user", "content": "Hello"}]))
    assert "private refusal" not in capsys.readouterr().out


def test_provider_rejects_malformed_tool_call_arguments():
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="test-model")
    provider.client.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        tool_calls=[
                            SimpleNamespace(
                                function=SimpleNamespace(
                                    name="say_radio",
                                    arguments='{"type":"say_radio","channel":"Command"}',
                                )
                            )
                        ]
                    )
                )
            ]
        )
    )

    with pytest.raises(ProviderError, match="invalid tool arguments"):
        asyncio.run(provider.generate([{"role": "user", "content": "Say hello"}]))


def _rate_limit_error():
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    return RateLimitError("rate limited", response=httpx.Response(429, request=request), body=None)


def _say_hello_completion():
    call = SimpleNamespace(
        function=SimpleNamespace(
            name="say_radio",
            arguments='{"type":"say_radio","channel":"Common","message":"Hello"}',
        )
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))])


def test_provider_falls_back_to_secondary_model_on_rate_limit():
    provider = OpenAICompatibleProvider(
        base_url="http://localhost:11434/v1", model="primary", fallback_model="backup"
    )
    create = AsyncMock(side_effect=[_rate_limit_error(), _say_hello_completion()])
    provider.client.chat.completions.create = create

    actions = asyncio.run(provider.generate([{"role": "user", "content": "hi"}]))

    assert actions[0].type == "say_radio"
    assert [call.kwargs["model"] for call in create.await_args_list] == ["primary", "backup"]


def test_provider_rate_limit_without_fallback_is_provider_error():
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="primary")
    provider.client.chat.completions.create = AsyncMock(side_effect=_rate_limit_error())

    with pytest.raises(ProviderError):
        asyncio.run(provider.generate([{"role": "user", "content": "hi"}]))


def test_provider_does_not_repeat_a_rate_limited_fallback():
    provider = OpenAICompatibleProvider(
        base_url="http://localhost/v1", model="primary", fallback_model="backup"
    )
    create = AsyncMock(side_effect=_rate_limit_error())
    provider.client.chat.completions.create = create

    with pytest.raises(ProviderError, match="RateLimitError, status=429"):
        asyncio.run(provider.generate([]))
    assert create.await_count == 2


def test_provider_errors_do_not_include_upstream_text():
    provider = OpenAICompatibleProvider(base_url="http://localhost/v1", model="primary")
    response = httpx.Response(400, request=httpx.Request("POST", "http://localhost"))
    provider.client.chat.completions.create = AsyncMock(
        side_effect=BadRequestError("sensitive echoed request", response=response, body=None)
    )

    with pytest.raises(ProviderError) as raised:
        asyncio.run(provider.generate([]))
    assert str(raised.value) == "LLM request failed (BadRequestError, status=400)"
    assert raised.value.__suppress_context__


def test_openai_defaults_use_the_default_model_without_an_explicit_override(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-cloud-key")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    provider = OpenAICompatibleProvider.from_environment()
    assert provider.model == DEFAULT_MODEL


def test_cloud_defaults_require_api_key_but_custom_local_endpoint_does_not(monkeypatch):
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LLM_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ProviderConfigurationError, match="LLM_API_KEY"):
        GeminiLiveProvider.from_environment()
    monkeypatch.setenv("LLM_API_KEY", "test-cloud-key")
    cloud = GeminiLiveProvider.from_environment()
    assert cloud.model == DEFAULT_MODEL
    assert cloud.fallback_model == "gemini-3.8-live"
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8080/v1")
    monkeypatch.setenv("LLM_MODEL", "local")
    monkeypatch.delenv("LLM_API_KEY")
    local = OpenAICompatibleProvider.from_environment()
    assert local.model == "local"


@pytest.mark.parametrize("model", ["gemini-4-live", "GEMINI-3.8-LIVE", "some-live-model"])
def test_live_model_names_select_the_live_provider(monkeypatch, model):
    from app.main import create_service

    monkeypatch.setenv("LLM_API_KEY", "test-cloud-key")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_MODEL", model)
    create_service.cache_clear()
    try:
        assert isinstance(create_service().provider, GeminiLiveProvider)
    finally:
        create_service.cache_clear()


def test_non_live_model_names_use_openai_chat_completions(monkeypatch):
    from app.main import create_service

    monkeypatch.setenv("LLM_API_KEY", "test-cloud-key")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash-lite")
    create_service.cache_clear()
    try:
        provider = create_service().provider
        assert isinstance(provider, OpenAICompatibleProvider)
        assert not isinstance(provider, GeminiLiveProvider)
    finally:
        create_service.cache_clear()


def _connection_error():
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    return APIConnectionError(message="connection refused", request=request)


def _server_error():
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    return InternalServerError(
        "upstream unavailable", response=httpx.Response(503, request=request), body=None
    )


def test_provider_retries_transient_connection_errors_then_succeeds(monkeypatch):
    monkeypatch.setattr("app.provider.RETRY_BACKOFF_BASE_SECONDS", 0.0)
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="primary")
    create = AsyncMock(side_effect=[_connection_error(), _say_hello_completion()])
    provider.client.chat.completions.create = create

    actions = asyncio.run(provider.generate([{"role": "user", "content": "hi"}]))

    assert actions[0].type == "say_radio"
    assert [call.kwargs["model"] for call in create.await_args_list] == ["primary", "primary"]


def test_provider_retries_transient_server_errors_and_stays_bounded(monkeypatch):
    monkeypatch.setattr("app.provider.RETRY_BACKOFF_BASE_SECONDS", 0.0)
    provider = OpenAICompatibleProvider(
        base_url="http://localhost:11434/v1", model="primary", transient_retries=2
    )
    create = AsyncMock(side_effect=[_connection_error(), _server_error(), _connection_error()])
    provider.client.chat.completions.create = create

    with pytest.raises(ProviderError, match=r"APIConnectionError, status=None"):
        asyncio.run(provider.generate([{"role": "user", "content": "hi"}]))
    assert create.await_count == 3


def test_provider_transient_retries_can_be_disabled(monkeypatch):
    monkeypatch.setattr("app.provider.RETRY_BACKOFF_BASE_SECONDS", 0.0)
    provider = OpenAICompatibleProvider(
        base_url="http://localhost:11434/v1", model="primary", transient_retries=0
    )
    create = AsyncMock(side_effect=_connection_error())
    provider.client.chat.completions.create = create

    with pytest.raises(ProviderError, match=r"APIConnectionError, status=None"):
        asyncio.run(provider.generate([{"role": "user", "content": "hi"}]))
    assert create.await_count == 1


def test_provider_timeout_errors_are_not_retried():
    request = httpx.Request("POST", "http://localhost/v1/chat/completions")
    provider = OpenAICompatibleProvider(base_url="http://localhost:11434/v1", model="primary")
    create = AsyncMock(side_effect=APITimeoutError(request))
    provider.client.chat.completions.create = create

    with pytest.raises(ProviderTimeoutError):
        asyncio.run(provider.generate([{"role": "user", "content": "hi"}]))
    assert create.await_count == 1


def test_provider_skips_retries_when_deadline_budget_is_too_small(monkeypatch):
    monkeypatch.setattr("app.provider.RETRY_BACKOFF_BASE_SECONDS", 0.0)
    provider = OpenAICompatibleProvider(
        base_url="http://localhost:11434/v1", model="primary", deadline_seconds=0.5
    )
    create = AsyncMock(side_effect=_connection_error())
    provider.client.chat.completions.create = create

    with pytest.raises(ProviderError, match=r"APIConnectionError, status=None"):
        asyncio.run(provider.generate([{"role": "user", "content": "hi"}]))
    assert create.await_count == 1


def test_provider_caps_retry_request_timeout_to_remaining_deadline(monkeypatch):
    monkeypatch.setattr("app.provider.RETRY_BACKOFF_BASE_SECONDS", 0.0)
    provider = OpenAICompatibleProvider(
        base_url="http://localhost:11434/v1", model="primary", deadline_seconds=9.5
    )
    create = AsyncMock(side_effect=[_connection_error(), _say_hello_completion()])
    provider.client.chat.completions.create = create

    actions = asyncio.run(provider.generate([{"role": "user", "content": "hi"}]))

    assert actions[0].type == "say_radio"
    first, retry_call = create.await_args_list
    assert "timeout" not in first.kwargs
    capped = retry_call.kwargs["timeout"]
    assert 7.0 <= capped <= 9.5 - RETRY_TIMEOUT_RESERVE_SECONDS


def test_provider_falls_back_after_transient_retries_when_enabled(monkeypatch):
    monkeypatch.setattr("app.provider.RETRY_BACKOFF_BASE_SECONDS", 0.0)

    async def create(**kwargs):
        if kwargs["model"] == "primary":
            raise _connection_error()
        return _say_hello_completion()

    provider = OpenAICompatibleProvider(
        base_url="http://localhost:11434/v1",
        model="primary",
        fallback_model="backup",
        transient_retries=1,
        fallback_on_transient=True,
    )
    mock = AsyncMock(side_effect=create)
    provider.client.chat.completions.create = mock

    actions = asyncio.run(provider.generate([{"role": "user", "content": "hi"}]))

    assert actions[0].type == "say_radio"
    assert [call.kwargs["model"] for call in mock.await_args_list] == [
        "primary",
        "primary",
        "backup",
    ]


def test_provider_does_not_fall_back_on_transient_failures_by_default(monkeypatch):
    monkeypatch.setattr("app.provider.RETRY_BACKOFF_BASE_SECONDS", 0.0)
    provider = OpenAICompatibleProvider(
        base_url="http://localhost:11434/v1", model="primary", fallback_model="backup"
    )
    create = AsyncMock(side_effect=_connection_error())
    provider.client.chat.completions.create = create

    with pytest.raises(ProviderError, match=r"APIConnectionError, status=None"):
        asyncio.run(provider.generate([{"role": "user", "content": "hi"}]))
    assert [call.kwargs["model"] for call in create.await_args_list] == ["primary", "primary"]


def test_transient_retry_environment_knobs(monkeypatch):
    for name in (
        "LLM_BASE_URL",
        "LLM_MODEL",
        "LLM_API_KEY",
        "LLM_FALLBACK_MODEL",
        "LLM_TRANSIENT_RETRIES",
        "LLM_FALLBACK_TRANSIENT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")

    default = OpenAICompatibleProvider.from_environment()
    assert default.transient_retries == 1
    assert default.fallback_on_transient is False
    assert default.deadline_seconds is None

    monkeypatch.setenv("LLM_TRANSIENT_RETRIES", "2")
    monkeypatch.setenv("LLM_FALLBACK_TRANSIENT", "on")
    configured = OpenAICompatibleProvider.from_environment(deadline_seconds=9.0)
    assert configured.transient_retries == 2
    assert configured.fallback_on_transient is True
    assert configured.deadline_seconds == 9.0

    monkeypatch.setenv("LLM_TRANSIENT_RETRIES", "0")
    assert OpenAICompatibleProvider.from_environment().transient_retries == 0

    for bad in ("abc", "-1", "4"):
        monkeypatch.setenv("LLM_TRANSIENT_RETRIES", bad)
        with pytest.raises(ProviderConfigurationError, match="LLM_TRANSIENT_RETRIES"):
            OpenAICompatibleProvider.from_environment()


def test_transient_retry_constructor_validation():
    base = {"base_url": "http://localhost:11434/v1", "model": "primary"}
    with pytest.raises(ProviderConfigurationError, match="LLM_TRANSIENT_RETRIES"):
        OpenAICompatibleProvider(transient_retries=4, **base)
    with pytest.raises(ProviderConfigurationError, match="LLM_DEADLINE_SECONDS"):
        OpenAICompatibleProvider(deadline_seconds=-1.0, **base)
