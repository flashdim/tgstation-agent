"""OpenAI-compatible tool-calling provider."""

import json
import logging
import os
from typing import Protocol

from openai import APIError, AsyncOpenAI, RateLimitError
from pydantic import TypeAdapter, ValidationError

from app.protocol import MAX_ACTIONS, Action, TickResponse

logger = logging.getLogger(__name__)
_ACTION_ADAPTER = TypeAdapter(Action)


class ProviderError(Exception):
    """The configured model could not produce a valid action response."""


class ProviderConfigurationError(Exception):
    """The model endpoint or model name is missing or invalid."""


class ActionProvider(Protocol):
    async def generate(self, messages: list[dict[str, str]]) -> list[Action]: ...


def _function_tools() -> list[dict[str, object]]:
    schema = _ACTION_ADAPTER.json_schema()
    definitions = schema["$defs"]
    tools = []
    for variant in schema["oneOf"]:
        definition_name = variant["$ref"].rsplit("/", maxsplit=1)[-1]
        parameters = json.loads(json.dumps(definitions[definition_name]))
        for prop in parameters.get("properties", {}).values():
            if "const" in prop:
                prop["enum"] = [prop.pop("const")]
        action_type = parameters["properties"]["type"]["enum"][0]
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": action_type,
                    "description": f"Perform the {action_type} action.",
                    "parameters": parameters,
                    "strict": True,
                },
            }
        )
    return tools


class OpenAICompatibleProvider:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 8.0,
        fallback_model: str | None = None,
    ) -> None:
        if not model.strip():
            raise ProviderConfigurationError("LLM_MODEL must be configured")
        if not base_url.strip():
            raise ProviderConfigurationError("LLM_BASE_URL must be configured")
        self.model = model
        self.fallback_model = (fallback_model or "").strip() or None
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key or "local-llm",
            timeout=timeout_seconds,
            max_retries=0,
        )

    @classmethod
    def from_environment(cls) -> "OpenAICompatibleProvider":
        return cls(
            base_url=os.getenv("LLM_BASE_URL", "http://host.docker.internal:11434/v1"),
            model=os.getenv("LLM_MODEL", ""),
            api_key=os.getenv("LLM_API_KEY") or None,
            timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "8.0")),
            fallback_model=os.getenv("LLM_FALLBACK_MODEL") or None,
        )

    async def _complete(self, model: str, messages: list[dict[str, str]]):
        return await self.client.chat.completions.create(
            model=model,
            messages=messages,
            tools=_function_tools(),
            tool_choice="auto",
            parallel_tool_calls=True,
        )

    async def generate(self, messages: list[dict[str, str]]) -> list[Action]:
        try:
            try:
                completion = await self._complete(self.model, messages)
            except RateLimitError:
                if not self.fallback_model:
                    raise
                logger.warning(
                    "Rate limited on %s; retrying with %s", self.model, self.fallback_model
                )
                completion = await self._complete(self.fallback_model, messages)
        except APIError as exc:
            raise ProviderError(f"LLM request failed: {exc!r}") from exc

        if not completion.choices:
            raise ProviderError("LLM returned an empty completion")
        message = completion.choices[0].message
        if not message.tool_calls:
            return []
        if len(message.tool_calls) > MAX_ACTIONS:
            raise ProviderError("LLM returned more actions than the protocol allows")

        actions: list[Action] = []
        try:
            for tool_call in message.tool_calls:
                function = tool_call.function
                arguments = json.loads(function.arguments)
                action = _ACTION_ADAPTER.validate_python(arguments)
                if action.type != function.name:
                    raise ProviderError("Tool name does not match action type")
                actions.append(action)
            TickResponse(version=1, tick_id=1, actions=actions)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ProviderError("LLM returned invalid tool arguments") from exc
        return actions
