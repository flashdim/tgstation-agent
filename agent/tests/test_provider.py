import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import TypeAdapter

from app.protocol import Action
from app.provider import (
    OpenAICompatibleProvider,
    ProviderConfigurationError,
    ProviderError,
    _function_tools,
)


def test_function_tools_cover_all_protocol_action_types():
    tools = _function_tools()
    names = {tool["function"]["name"] for tool in tools}
    schema = TypeAdapter(Action).json_schema()
    expected = {
        definition["properties"]["type"]["const"] for definition in schema["$defs"].values()
    }

    assert names == expected
    assert all(tool["function"]["strict"] for tool in tools)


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
    import httpx
    from openai import RateLimitError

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
