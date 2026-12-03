"""OpenAI-compatible tool-calling provider."""

import asyncio
import json
import logging
import math
import os
import time
from typing import Protocol

from openai import APIError, APITimeoutError, AsyncOpenAI, RateLimitError
from openai.types.chat import ChatCompletion
from pydantic import TypeAdapter, ValidationError

from app import diagnostics
from app.protocol import MAX_ACTIONS, Action, TickResponse

logger = logging.getLogger(__name__)
_ACTION_ADAPTER = TypeAdapter(Action)
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 9.0


class ProviderError(Exception):
    """The configured model could not produce a valid action response."""


class ProviderConfigurationError(Exception):
    """The model endpoint or model name is missing or invalid."""


def duration_from_environment(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        raise ProviderConfigurationError(f"{name} must be a positive finite number") from None
    if not math.isfinite(value) or value <= 0:
        raise ProviderConfigurationError(f"{name} must be a positive finite number")
    return value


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
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        fallback_model: str | None = None,
    ) -> None:
        if not model.strip():
            raise ProviderConfigurationError("LLM_MODEL must be configured")
        if not base_url.strip():
            raise ProviderConfigurationError("LLM_BASE_URL must be configured")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ProviderConfigurationError("LLM_TIMEOUT_SECONDS must be a positive finite number")
        if base_url.rstrip("/") == DEFAULT_BASE_URL.rstrip("/") and not (api_key or "").strip():
            raise ProviderConfigurationError("LLM_API_KEY is required for the default cloud provider")
        self.model = model
        self.fallback_model = (fallback_model or "").strip() or None
        self._diagnostic_secrets = (api_key,) if api_key else ()
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key or "local-llm",
            timeout=timeout_seconds,
            max_retries=0,
        )

    @classmethod
    def from_environment(cls) -> "OpenAICompatibleProvider":
        return cls(
            base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL),
            model=os.getenv("LLM_MODEL", DEFAULT_MODEL),
            api_key=os.getenv("LLM_API_KEY") or None,
            timeout_seconds=duration_from_environment(
                "LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS
            ),
            fallback_model=os.getenv("LLM_FALLBACK_MODEL") or None,
        )

    async def _complete(self, model: str, messages: list[dict[str, str]]) -> ChatCompletion:
        tools = _function_tools()
        attempt = "primary" if model == self.model else "fallback"
        started = time.monotonic()
        diagnostics.emit(
            "provider.dispatch", direction="outbound", operation="chat.completions.create",
            attempt=attempt, model=model, messages=messages, tools=tools,
            extra_secrets=self._diagnostic_secrets,
        )
        try:
            completion = await self.client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                parallel_tool_calls=True,
            )
        except (APIError, asyncio.CancelledError) as exc:
            outcome = (
                "provider_timeout" if isinstance(exc, APITimeoutError)
                else "cancelled" if isinstance(exc, asyncio.CancelledError)
                else "provider_error"
            )
            ctx = diagnostics.context.get()
            if ctx is not None:
                ctx["provider_outcome"] = outcome
            diagnostics.emit(
                "provider.response", direction="inbound", operation="chat.completions.create",
                attempt=attempt, model=model, outcome=outcome, error_type=type(exc).__name__,
                status=getattr(exc, "status_code", None),
                elapsed_ms=round((time.monotonic() - started) * 1000, 2),
                extra_secrets=self._diagnostic_secrets,
            )
            raise
        response = (
            completion.model_dump(mode="json")
            if hasattr(completion, "model_dump")
            else {
                "choices": [
                    {
                        "message": {
                            "content": getattr(choice.message, "content", None),
                            "tool_calls": [
                                {
                                    "name": call.function.name,
                                    "arguments": call.function.arguments,
                                }
                                for call in (choice.message.tool_calls or [])
                            ],
                        }
                    }
                    for choice in completion.choices
                ]
            }
        )
        diagnostics.emit(
            "provider.response", direction="inbound", operation="chat.completions.create",
            attempt=attempt, model=model, outcome="success",
            elapsed_ms=round((time.monotonic() - started) * 1000, 2), body=response,
            extra_secrets=self._diagnostic_secrets,
        )
        return completion

    async def generate(self, messages: list[dict[str, str]]) -> list[Action]:
        try:
            try:
                completion = await self._complete(self.model, messages)
            except RateLimitError:
                if not self.fallback_model or self.fallback_model == self.model:
                    raise
                logger.warning("LLM primary model rate limited; trying configured fallback once")
                completion = await self._complete(self.fallback_model, messages)
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            raise ProviderError(
                f"LLM request failed ({type(exc).__name__}, status={status})"
            ) from None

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
