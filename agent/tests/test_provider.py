import asyncio
import re
from pathlib import Path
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

PROTOCOL_DOC = Path(__file__).resolve().parents[2] / "docs" / "protocol.md"


def test_function_tools_cover_all_protocol_action_types():
    tools = _function_tools()
    names = {tool["function"]["name"] for tool in tools}
    schema = TypeAdapter(Action).json_schema()
    expected = {
        definition["properties"]["type"]["const"] for definition in schema["$defs"].values()
    }

    assert names == expected
    assert all(tool["function"]["strict"] for tool in tools)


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
