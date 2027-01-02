"""Gemini Live and OpenAI-compatible tool-calling providers."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Protocol

from google import genai
from google.genai.errors import APIError as GeminiAPIError
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from websockets.exceptions import InvalidStatus

from app import diagnostics
from app.protocol import MAX_ACTIONS, Action

if TYPE_CHECKING:
    from app.live_session import GeminiLiveSession

ToolAction = Action
_ACTION_ADAPTER = TypeAdapter(ToolAction)


class _ToolResponse(BaseModel):
    actions: list[ToolAction] = Field(max_length=MAX_ACTIONS)


DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_LIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta (Gemini Live websocket)"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL = "gemini-3.8-live"
DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_CONTEXT_TOKENS = 131072
DEFAULT_OUTPUT_TOKENS = 1024
REQUEST_FRAMING_ALLOWANCE = 1024
# Bounded same-model retries for transient failures (connection errors, HTTP 5xx). Retries are
# attempted only while the shared generation-deadline budget allows; see issue #216.
DEFAULT_TRANSIENT_RETRIES = 1
MAX_TRANSIENT_RETRIES = 3
RETRY_BACKOFF_BASE_SECONDS = 0.25
RETRY_MAX_BACKOFF_SECONDS = 1.0
RETRY_MIN_REMAINING_SECONDS = 1.0
RETRY_TIMEOUT_RESERVE_SECONDS = 0.25


class ProviderError(Exception):
    """The configured model could not produce a valid action response."""


class ProviderTimeoutError(ProviderError):
    """The provider did not respond within its configured timeout."""


class ProviderConfigurationError(Exception):
    """The model endpoint or model name is missing or invalid."""


class ContextBudgetError(ProviderError):
    """The current request cannot fit without discarding authoritative input."""


class NativeOutputError(ProviderError):
    """The Live API replied with narration or media but no executable tool call (#242)."""


def _positive_integer_from_environment(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        raise ProviderConfigurationError(f"{name} must be a positive integer") from None
    if value <= 0:
        raise ProviderConfigurationError(f"{name} must be a positive integer")
    return value


class RequestBudget:
    def __init__(self, context_tokens: int, output_tokens: int):
        if context_tokens <= 0 or output_tokens <= 0 or output_tokens >= context_tokens:
            raise ProviderConfigurationError("output budget must be positive and below context budget")
        self.context_tokens = context_tokens
        self.output_tokens = output_tokens

    @classmethod
    def from_environment(cls) -> RequestBudget:
        return cls(
            _positive_integer_from_environment("LLM_CONTEXT_TOKENS", DEFAULT_CONTEXT_TOKENS),
            _positive_integer_from_environment("LLM_OUTPUT_TOKENS", DEFAULT_OUTPUT_TOKENS),
        )

    def estimate(self, request: dict, message_count: int) -> int:
        serialized = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return len(serialized) + REQUEST_FRAMING_ALLOWANCE + 64 * message_count

    def fits(self, request: dict, message_count: int) -> bool:
        return self.estimate(request, message_count) + self.output_tokens <= self.context_tokens


@asynccontextmanager
async def _live_phase(phase: str, attempt: str):
    started = time.monotonic()
    result = "success"
    try:
        yield
    except BaseException as exc:
        result = "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
        raise
    finally:
        diagnostics.record(
            "DEBUG", diagnostics.TO, diagnostics.LLM,
            tool_call="provider.phase",
            attempt=attempt,
            phase=phase,
            result=result,
            elapsed_ms=round((time.monotonic() - started) * 1000, 2),
        )


def duration_from_environment(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        raise ProviderConfigurationError(f"{name} must be a positive finite number") from None
    if not math.isfinite(value) or value <= 0:
        raise ProviderConfigurationError(f"{name} must be a positive finite number")
    return value


def transient_retries_from_environment() -> int:
    raw = os.getenv("LLM_TRANSIENT_RETRIES")
    if raw is None or not raw.strip():
        return DEFAULT_TRANSIENT_RETRIES
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if not 0 <= value <= MAX_TRANSIENT_RETRIES:
        raise ProviderConfigurationError(
            f"LLM_TRANSIENT_RETRIES must be an integer from 0 to {MAX_TRANSIENT_RETRIES}"
        )
    return value


def _transient_retryable(exc: BaseException) -> bool:
    """Connection resets and HTTP 5xx fail fast enough to retry within the deadline.

    Timeouts already consumed their full per-attempt budget, so they are never retried here;
    explicit 429s keep their existing one-shot fallback behaviour instead.
    """
    if isinstance(exc, (ProviderError, RateLimitError)):
        return False
    if isinstance(exc, APITimeoutError):
        return False
    if isinstance(exc, APIConnectionError):
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and 500 <= status < 600


def _coarse_error_class(exc: BaseException) -> str:
    if isinstance(exc, APITimeoutError):
        return "timeout"
    if isinstance(exc, RateLimitError):
        return "rate_limit"
    if isinstance(exc, APIConnectionError):
        return "connection"
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and 500 <= status < 600:
        return "server_error"
    if isinstance(status, int):
        return "client_error"
    return type(exc).__name__


class ActionProvider(Protocol):
    async def generate(self, messages: list[dict[str, str]]) -> list[ToolAction]: ...


def _strip_titles(node: object) -> object:
    """Recursively drop Pydantic's auto-generated ``title`` annotations.

    Titles are human-doc metadata; on the OpenAI wire they cost ~2 KB per request (~9%
    of the tool schema) that constrained decoding and validation never read. Live
    declarations already exclude them via _LIVE_SCHEMA_KEYS. See issue #217.
    """
    if isinstance(node, dict):
        return {key: _strip_titles(value) for key, value in node.items() if key != "title"}
    if isinstance(node, list):
        return [_strip_titles(item) for item in node]
    return node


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
            _flatten_nullable(prop)
        action_type = parameters["properties"]["type"]["enum"][0]
        description = f"Perform the {action_type} action."
        if action_type == "state_laws":
            description = (
                "Invoke the game's State Laws behavior using its current laws and settings. "
                "Provide no law text."
            )
        elif action_type == "crew_manifest":
            description = (
                "Request the current in-game Crew Manifest UI data, including department-grouped "
                "crew names, ranks and trims plus open positions. The result arrives in a later "
                "tick's action_results; do not claim roster details until that result is supplied."
            )
        elif action_type == "crew_monitor":
            description = (
                "Request the current AI suit-sensor crew monitor data, including only readings "
                "available from each crew member's sensor mode. The result arrives in a later "
                "tick's action_results; do not claim health or location details until supplied."
            )
        elif action_type == "alert_list":
            description = (
                "Request the current AI alert list, including active alarm areas and linked camera "
                "refs. The result arrives in a later tick's action_results; use jump_to_camera only "
                "with a linked ref present in current camera.destinations."
            )
        elif action_type == "jump_to_camera":
            description = (
                "Request a camera or area from the current camera.destinations using its ref. "
                "The new view must be verified by subsequent perception."
            )
        elif action_type == "examine":
            description = (
                "Examine a visible entity using its ref from the latest snapshot.entities only. "
                "Never guess or reuse an old ref, and respect the game's examine cooldown; avoid "
                "repeating an examine unless new information is needed."
            )
        elif action_type == "take_picture":
            description = (
                "Take a picture of a visible entity using its ref from the latest "
                "snapshot.entities only. The game stores the photo on your silicon camera; "
                "you receive a short text confirmation, never the image itself. Capture can "
                "fail while the camera is recharging or the target leaves camera view; never "
                "guess or reuse an old ref, and avoid taking pictures needlessly."
            )
        elif action_type == "say_radio":
            description = (
                "Speak to crew over an available, authorized radio channel, including ordinary "
                "conversation and answers to questions. Native model text/audio is not delivered "
                "to the game; use this tool for radio replies. The channel must exactly match one "
                "of this tick's radio_channels values (see current_tick_directives); 'Default', "
                "'None' and frequency numbers are never valid, and 'Common' counts only when the "
                "game lists it."
            )
        elif action_type == "ai_announcement":
            description = (
                "Broadcast important station-wide information; the game enforces a global rate "
                "limit."
            )
        elif action_type == "pda_message":
            description = (
                "Message a current messenger-network target_ref; never guess or reuse refs. Use "
                "pda_message for private communications to a supplied current target_ref. "
                "Optionally attach one of your stored photos by setting photo_ref to a ref from "
                "the latest photos list; the game rejects unknown or stale photo refs."
            )
        elif action_type == "track_mob":
            description = (
                "Follow a living character using its mob_ref from the latest perception snapshot. "
                "Tracking may fail if the character is no longer trackable by the station camera system."
            )
        elif action_type == "toggle_door_open":
            description = (
                "Toggle a door open or closed by current door_ref; confirm the new state later."
            )
        elif action_type == "toggle_door_bolt":
            description = (
                "Toggle door bolts (lock only) using door_ref; cooldown applies; admin-logged."
            )
        elif action_type == "set_door_electrified":
            description = (
                "Set electrification: true to electrify, false to de-electrify; cooldown applies; "
                "admin-logged."
            )
        elif action_type == "toggle_door_emergency_access":
            description = (
                "Set or clear a single airlock's emergency access override by door_ref, which "
                "blocks it against normal access rules until toggled again; the change is logged. "
                "Unrelated to toggle_emergency_access, which switches station-wide maintenance "
                "access through a communications console. Fails while the airlock is welded shut, "
                "unpowered, emagged or has AI control cut"
            )
        elif action_type == "hack_airlock_control":
            description = (
                "Start repairing an airlock whose AI control wire was cut, using door_ref from a "
                "snapshot entity with state 'ai_control_disabled'. It takes about 50 seconds, can "
                "be interrupted or fail, and the result reports acceptance only -- watch for the "
                "state changing to 'ai_control_hacked' before relying on it. Firewall-protected "
                "airlocks (cult doors) reject this"
            )
        elif action_type == "trigger_fire_alarm":
            description = (
                "Sound a visible fire alarm using device_ref from the latest snapshot.entities "
                "with kind 'fire_alarm'. Sounding it is loud, admin-logged game-side and starts "
                "the area's fire response, including linked automatic firelock lockdowns. DM "
                "revalidates power and construction state at dispatch; failures consume no cooldown"
            )
        elif action_type == "reset_fire_alarm":
            description = (
                "Silence a fire alarm using device_ref from the latest snapshot.entities with "
                "kind 'fire_alarm'. A sounding panel reports state including 'fire', but reset does "
                "not require an active fire: it succeeds on any visible powered panel, including "
                "right after trigger_fire_alarm to cancel a manual alarm or on an idle area. DM "
                "revalidates operational state at dispatch -- unpowered panels or cut reset wiring "
                "fail, and failures consume no cooldown"
            )
        elif action_type == "set_fire_alarm_auto_detect":
            description = (
                "Enable (state true) or disable (state false) automatic fire detection for the "
                "whole area containing a visible 'fire_alarm' panel given by device_ref. With it "
                "disabled, fires in that area do not automatically trigger alarms or close linked "
                "fire doors; any panel of the area controls the same flag. Requesting its current "
                "value fails and consumes no cooldown"
            )
        elif action_type == "toggle_camera_light":
            description = (
                "Toggle the camera lights on or off."
            )
        elif action_type == "toggle_sensors":
            description = (
                "Toggle the sensor augmentation overlay on or off; it adds the silicon HUDs "
                "(medical, security, diagnostic, and bot-path sensors) to the current view."
            )
        elif action_type == "read_security_records":
            description = (
                "Read the station security records database through a visible security "
                "records console using its ref from the latest snapshot.entities with kind "
                "'records_console'. Returns wanted status, security notes, crimes and "
                "citations for the exposed crew records. The result arrives in a later "
                "tick's action_results; do not claim record details until that result is "
                "supplied. Never guess or reuse an old console ref."
            )
        elif action_type == "read_medical_records":
            description = (
                "Read the station medical records database through a visible medical "
                "records console using its ref from the latest snapshot.entities with kind "
                "'records_console'. Returns physical and mental status, disabilities, "
                "blood type, notes and identity details for the exposed crew records. The "
                "result arrives in a later tick's action_results; do not claim record "
                "details until that result is supplied. Never guess or reuse an old "
                "console ref."
            )
        elif action_type == "set_wanted_status":
            description = (
                "Change a crew member's wanted status in the station security records "
                "database through a visible security records console using its ref from "
                "the latest snapshot.entities with kind 'records_console'. Target the "
                "record with the record_ref from a recent read_security_records result; "
                "statuses are none, suspected, arrest, incarcerated, parole or discharged, "
                "and the game rejects arrest for a record with no crimes on file. The "
                "outcome arrives in a later tick's action_results; do not claim the change "
                "took effect until that result is supplied. Never guess or reuse an old "
                "console ref or record ref."
            )
        elif action_type == "set_security_note":
            description = (
                "Replace a crew member's security note in the station security records "
                "database through a visible security records console using its ref from "
                "the latest snapshot.entities with kind 'records_console'. Target the "
                "record with the record_ref from a recent read_security_records result; "
                "the note is at most 500 characters and is sanitized game-side. The "
                "outcome arrives in a later tick's action_results; do not claim the note "
                "was saved until that result is supplied. Never guess or reuse an old "
                "console ref or record ref."
            )
        elif action_type == "add_medical_note":
            description = (
                "Append a medical note to a crew member's record in the station medical "
                "records database through a visible medical records console using its ref "
                "from the latest snapshot.entities with kind 'records_console'. Target the "
                "record with the record_ref from a recent read_medical_records result; "
                "the note is at most 500 characters, strictly sanitized game-side, and "
                "each record keeps only its three most recent notes. The outcome arrives "
                "in a later tick's action_results; do not claim the note was saved until "
                "that result is supplied. Never guess or reuse an old console ref or "
                "record ref."
            )
        elif action_type == "call_emergency_shuttle":
            description = (
                "Call the emergency shuttle with a written reason of at least 12 trimmed "
                "characters. Check station.shuttle.can_call first; the game rejects calls "
                "while the shuttle is refuelling or already moving, and you cannot recall "
                "the shuttle once called."
            )
        elif action_type == "set_security_level":
            description = (
                "Set the station security level to green or blue using a communications "
                "console from the latest snapshot.entities with kind 'communications'. "
                "Only green and blue are permitted; red, delta and doomsday-locked levels "
                "are rejected. Never guess or reuse an old console ref."
            )
        elif action_type == "toggle_emergency_access":
            description = (
                "Toggle emergency maintenance access station-wide using a communications "
                "console from the latest snapshot.entities with kind 'communications'. "
                "The console enforces a cooldown after a few free uses. Never guess or "
                "reuse an old console ref."
            )
        elif action_type == "set_status_message":
            description = (
                "Set the two-line station status display message using a communications "
                "console from the latest snapshot.entities with kind 'communications'. "
                "Each line is at most 40 characters. Never guess or reuse an old console ref."
            )
        elif action_type == "set_status_picture":
            description = (
                "Set the station status display picture using a communications console from "
                "the latest snapshot.entities with kind 'communications'. Use only approved "
                "picture names (for example blank, shuttle, biohazard, lockdown, "
                "greenalert, bluealert, redalert, deltaalert, radiation, currentalert). "
                "Never guess or reuse an old console ref."
            )
        elif action_type == "toggle_floor_bolts":
            description = (
                "Toggle the station's security floor bolts through your AI core. Takes no "
                "arguments; applied station-wide to every door that supports bolting."
            )
        elif action_type == "set_auto_announce_channel":
            description = (
                "Set which radio channel the Automated Announcement System posts to, using an "
                "exact name ('Default', 'None', or a department/channel name). This vocabulary is "
                "announcement-only; say_radio channels come from this tick's radio_channels."
            )
        elif action_type == "set_core_display":
            description = (
                "Change the icon shown for your AI core using one exact option name that fits "
                "your current personality profile. Flavor only; grants no authority."
            )
        elif action_type == "set_ai_status_display":
            description = (
                "Set the emotion shown on station-wide status displays using one exact option "
                "name matching your current mood and personality; check-ins prompt you to keep "
                "it in sync."
            )
        elif action_type == "speak_via_holopad":
            description = (
                "Say something aloud through your active holopad projection. Crew near the pad see "
                "your hologram and hear you, and their nearby speech arrives as speech events. "
                "Requires an active self-projection via project_on_holopad; the game refuses with "
                "not_available when none is active."
            )
        elif action_type == "hangup_holopad":
            description = (
                "Terminate an active holopad call using the pad's ref from the latest "
                "snapshot.entities with kind 'holopad' that is currently in use. The call ends "
                "immediately; both parties lose the voice connection."
            )
        elif action_type == "project_on_holopad":
            description = (
                "Project your holographic image onto a holopad using its ref from the latest "
                "snapshot.entities with kind 'holopad' that is not already projecting. Crew near "
                "the pad see you and can speak with you: use speak_via_holopad to talk and "
                "project_off_holopad to end the projection. Pads outside your view become "
                "reachable after jump_to_camera to their area from camera.destinations."
            )
        elif action_type == "project_off_holopad":
            description = (
                "End your holopad projection using the pad's ref from the latest snapshot.entities "
                "with kind 'holopad' that is currently projecting (state includes 'projecting')."
            )
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": action_type,
                    "description": description,
                    "parameters": _strip_titles(parameters),
                    "strict": True,
                },
            }
        )
    return tools


def tool_names() -> list[str]:
    """Sorted names of every action exposed to providers.

    Both transports expose this same set (parity is test-enforced), so it is a
    stable capability surface for boot-time logging (#213).
    """
    return sorted(str(tool["function"]["name"]) for tool in _function_tools())


def tool_schema_bytes() -> int:
    """Serialized size of the OpenAI-compatible tool schemas sent to providers."""
    return len(json.dumps(_function_tools(), ensure_ascii=True))


def _flatten_nullable(prop: dict) -> None:
    """Fold Pydantic's ``anyOf: [<type>, {type: null}]`` into a flat ``nullable`` schema.

    Live function declarations only accept the flat OpenAPI-style subset; optional action
    fields like ``PdaMessage.photo_ref`` must not reach them as ``anyOf``.
    """
    branches = prop.pop("anyOf", None)
    if not branches:
        return
    non_null = [branch for branch in branches if branch.get("type") != "null"]
    if len(non_null) != 1 or len(non_null) == len(branches):
        prop["anyOf"] = branches  # Not a simple optional; leave unions intact for other consumers.
        return
    prop.update({key: value for key, value in non_null[0].items() if key not in prop})
    prop["nullable"] = True


_LIVE_SCHEMA_KEYS = {
    "description", "enum", "format", "items", "maxItems", "maxLength", "maximum",
    "minItems", "minLength", "minimum", "nullable", "properties", "required", "type",
}
_UNSUPPORTED_LIVE_SCHEMA_KEYS = {"$defs", "$ref", "allOf", "anyOf", "oneOf"}


def _failure_level(exc: BaseException) -> str:
    """Rate limits and timeouts warn; anything else means the LLM is unavailable."""
    if isinstance(exc, asyncio.CancelledError):
        return "DEBUG"
    if isinstance(exc, TimeoutError) or _status_code(exc) == 429:
        return "WARN"
    return "ERROR"


def _live_schema(schema: dict) -> dict:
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


def _live_function_declarations() -> list[dict]:
    return [
        {
            "name": tool["function"]["name"],
            "description": tool["function"]["description"],
            "parameters": _live_schema(tool["function"]["parameters"]),
        }
        for tool in _function_tools()
    ]


def _status_code(exc: Exception) -> int | None:
    if isinstance(exc, GeminiAPIError):
        value = exc.code
    elif isinstance(exc, InvalidStatus):
        value = exc.response.status_code
    elif isinstance(exc, APIStatusError):
        value = exc.status_code
    else:
        return None
    return value if type(value) is int and 100 <= value <= 599 else None


def _safe_log_text(message: object) -> str | None:
    """Canonicalize a message for logging: sanitized, printable, single-line, truncated."""
    safe = diagnostics.sanitize(message)
    if not isinstance(safe, str):
        return None
    safe = "".join(char for char in safe if char.isprintable())
    safe = " ".join(safe.split())[:180]
    return safe or None


def _internal_error_fields(exc: BaseException) -> dict[str, str]:
    """Issue #242: log the message of agent-authored failures so same-``error_type``
    failures (empty tool call vs duplicate call IDs vs context budget vs connection loss)
    are classifiable from one production line without reading code.

    Only ``ProviderError``-family exceptions qualify -- their messages are static strings
    built from validated sizes and IDs. Foreign SDK exceptions are never stringified here;
    those keep surfacing through their structured fields (type name, HTTP status).
    """
    if not isinstance(exc, ProviderError):
        return {}
    message = _safe_log_text(str(exc))
    return {"error_message": message} if message else {}


def _provider_error_fields(exc: Exception) -> dict[str, str]:
    """Extract only short, structured provider error fields; never stringify exceptions."""
    body = getattr(exc, "response_json", None)
    if not isinstance(body, dict):
        body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(error, dict):
        error = {}

    provider_code = error.get("status") or error.get("code") or getattr(exc, "type", None)
    if type(provider_code) is int:
        provider_code = None
    message = error.get("message")
    if not isinstance(message, str):
        message = getattr(exc, "message", None)
    if not isinstance(message, str) and isinstance(exc, InvalidStatus):
        message = getattr(exc.response, "reason_phrase", None)

    fields: dict[str, str] = {}
    if isinstance(provider_code, str) and re.fullmatch(r"[A-Za-z0-9_.:/-]{1,64}", provider_code):
        fields["provider_code"] = provider_code
    if isinstance(message, str):
        safe_message = _safe_log_text(message)
        if safe_message is not None:
            fields["error_summary"] = safe_message
    return fields


def _validated_live_actions(calls: list) -> list[ToolAction]:
    if len(calls) > MAX_ACTIONS:
        raise ProviderError("Live API returned more actions than the protocol allows")
    actions: list[ToolAction] = []
    try:
        for call in calls:
            action = _ACTION_ADAPTER.validate_python(call.args)
            if action.type != call.name:
                raise ProviderError("Live tool name does not match action type")
            actions.append(action)
        _ToolResponse(actions=actions)
    except (ValidationError, AttributeError, TypeError):
        raise ProviderError("Live API returned invalid tool arguments") from None
    return actions


def _has_native_output(event) -> bool:
    content = getattr(event, "server_content", None)
    if content is None:
        return False
    transcription = getattr(content, "output_transcription", None)
    if getattr(transcription, "text", None):
        return True
    turn = getattr(content, "model_turn", None)
    return any(
        (getattr(part, "text", None) and not getattr(part, "thought", False))
        or getattr(getattr(part, "inline_data", None), "data", None)
        for part in (getattr(turn, "parts", None) or [])
    )


def _check_live_output(actions: list[ToolAction], native_output: bool, owner) -> None:
    """Issue #236 Q4 / #242: narration-only turns are already accounted for by the
    usage-based retention path, so they log ONE WARN carrying a running counter instead of
    the old WARN-plus-ERROR double-log, then fail the turn closed via NativeOutputError.
    The session runner suppresses its ERROR twin for this class specifically.

    A turn that produced neither validated actions nor any native output still fails closed
    (an empty response is a real failure), and native output accompanying valid tool calls
    keeps the validated actions as-is.
    """
    if native_output and not actions:
        owner.native_output_count += 1
        diagnostics.record(
            "WARN", diagnostics.FROM, diagnostics.LLM,
            tool_call="provider.live_output", provider="gemini_live",
            result="native_output", count=owner.native_output_count,
        )
        raise NativeOutputError("Live API returned native output without executable tools")


class GeminiLiveProvider:
    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_MODEL,
        fallback_model: str | None = DEFAULT_FALLBACK_MODEL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        budget: RequestBudget | None = None,
        compression_trigger_tokens: int | None = None,
        compression_target_tokens: int | None = None,
    ) -> None:
        if not (api_key or "").strip():
            raise ProviderConfigurationError("LLM_API_KEY is required for the default cloud provider")
        if not model.strip():
            raise ProviderConfigurationError("LLM_MODEL must be configured")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ProviderConfigurationError("LLM_TIMEOUT_SECONDS must be a positive finite number")
        self.api_key = api_key
        self.model = model
        self.base_url = GEMINI_LIVE_BASE_URL
        self.fallback_model = (fallback_model or "").strip() or None
        self.timeout_seconds = timeout_seconds
        self.budget = budget or RequestBudget(DEFAULT_CONTEXT_TOKENS, DEFAULT_OUTPUT_TOKENS)
        self.compression_trigger_tokens = (
            compression_trigger_tokens
            if compression_trigger_tokens is not None
            else self.budget.context_tokens // 2
        )
        self.compression_target_tokens = (
            compression_target_tokens
            if compression_target_tokens is not None
            else self.compression_trigger_tokens // 2
        )
        if not (
            type(self.compression_target_tokens) is int
            and type(self.compression_trigger_tokens) is int
            and 0 < self.compression_target_tokens < self.compression_trigger_tokens
            < self.budget.context_tokens - self.budget.output_tokens
        ):
            raise ProviderConfigurationError(
                "Live compression requires 0 < target < trigger < context minus output reserve"
            )
        # Issue #242 (#236 Q4): running count of narration-only turns logged since this
        # provider started, so the single native-output WARN can show its own frequency.
        self.native_output_count = 0

    @classmethod
    def from_environment(cls) -> GeminiLiveProvider:
        budget = RequestBudget.from_environment()
        trigger = _positive_integer_from_environment(
            "LLM_LIVE_COMPRESSION_TRIGGER_TOKENS", budget.context_tokens // 2
        )
        return cls(
            api_key=os.getenv("LLM_API_KEY", ""),
            model=os.getenv("LLM_MODEL", DEFAULT_MODEL),
            fallback_model=os.getenv("LLM_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL),
            timeout_seconds=duration_from_environment(
                "LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS
            ),
            budget=budget,
            compression_trigger_tokens=trigger,
            compression_target_tokens=_positive_integer_from_environment(
                "LLM_LIVE_COMPRESSION_TARGET_TOKENS", trigger // 2
            ),
        )

    def create_session(self) -> GeminiLiveSession:
        """Create private, disposable conversation state for one round."""
        from app.live_session import GeminiLiveSession

        return GeminiLiveSession(self)

    def request_fits(self, messages: list[dict[str, str]]) -> bool:
        request = {
            "model": max((self.model, self.fallback_model or ""), key=lambda m: len(json.dumps(m))),
            "config": {
                "response_modalities": ["AUDIO"],
                "output_audio_transcription": {},
                "system_instruction": messages[0]["content"],
                "tools": [{"function_declarations": _live_function_declarations()}],
                "history_config": {"initial_history_in_client_content": True},
                "max_output_tokens": self.budget.output_tokens,
            },
            "history": [
                {"role": "model" if m["role"] == "assistant" else "user",
                 "parts": [{"text": m["content"]}]}
                for m in messages[1:-1]
            ],
            "input": {"text": messages[-1]["content"]},
        }
        return self.budget.fits(request, len(messages))

    async def _complete(self, model: str, messages: list[dict[str, str]]) -> list[ToolAction]:
        if (
            len(messages) < 2
            or messages[0].get("role") != "system"
            or messages[-1].get("role") != "user"
            or any(message.get("role") not in {"user", "assistant"} for message in messages[1:])
        ):
            raise ProviderError("Invalid conversation messages")
        history = [
            {
                "role": "model" if message["role"] == "assistant" else "user",
                "parts": [{"text": message["content"]}],
            }
            for message in messages[1:-1]
        ]
        config = {
            "response_modalities": ["AUDIO"],
            "output_audio_transcription": {},
            "system_instruction": messages[0]["content"],
            "tools": [{"function_declarations": _live_function_declarations()}],
            "max_output_tokens": self.budget.output_tokens,
        }
        if history:
            config["history_config"] = {"initial_history_in_client_content": True}
        attempt = "primary" if model == self.model else "fallback"
        started = time.monotonic()
        diagnostics.record(
            "DEBUG", diagnostics.TO, diagnostics.LLM,
            tool_call="provider.attempt", provider="gemini_live",
            attempt=attempt, model=model,
        )
        diagnostics.raw(
            diagnostics.TO, diagnostics.LLM,
            {"event": "provider.dispatch", "operation": "live.connect",
             "attempt": attempt, "model": model, "messages": messages,
             "tools": config["tools"]},
            extra_secrets=(self.api_key,),
        )
        try:
            client = genai.Client(
                api_key=self.api_key,
                enterprise=False,
                http_options={"api_version": "v1beta", "retry_options": {"attempts": 1}},
            )
            async with (
                _live_phase("session", attempt),
                client.aio as live_client,
                live_client.live.connect(model=model, config=config) as session,
            ):
                if history:
                    async with _live_phase("send_history", attempt):
                        await session.send_client_content(turns=history, turn_complete=True)
                async with _live_phase("send_input", attempt):
                    await session.send_realtime_input(text=messages[-1]["content"])
                async with _live_phase("receive", attempt):
                    native_output = False
                    async for response in session.receive():
                        native_output |= _has_native_output(response)
                        if response.tool_call is not None:
                            calls = response.tool_call.function_calls
                            if not calls:
                                raise ProviderError("Live API returned an empty tool call")
                            actions = _validated_live_actions(calls)
                            break
                        if response.server_content and response.server_content.turn_complete:
                            actions = []
                            break
                    else:
                        raise ProviderError("Live API ended without a complete response")
                    _check_live_output(actions, native_output, self)
        except BaseException as exc:
            cancelled = isinstance(exc, asyncio.CancelledError)
            outcome = "cancelled" if cancelled else "provider_error"
            status = _status_code(exc) if isinstance(exc, Exception) else None
            level = "DEBUG" if cancelled else _failure_level(exc)
            diagnostics.record(
                level, diagnostics.FROM, diagnostics.LLM,
                tool_call="provider.result", provider="gemini_live",
                attempt=attempt, result=outcome,
                error_type=type(exc).__name__, status=status,
                elapsed_ms=round((time.monotonic() - started) * 1000, 2),
                **(_provider_error_fields(exc) if isinstance(exc, Exception) else {}),
                **_internal_error_fields(exc),
            )
            diagnostics.raw(
                diagnostics.FROM, diagnostics.LLM,
                {"event": "provider.response", "operation": "live.connect",
                 "attempt": attempt, "model": model, "outcome": outcome,
                 "error_type": type(exc).__name__, "status": status,
                 **(_provider_error_fields(exc) if isinstance(exc, Exception) else {}),
                 "elapsed_ms": round((time.monotonic() - started) * 1000, 2)},
                extra_secrets=(self.api_key,),
            )
            raise
        diagnostics.record(
            "INFO", diagnostics.FROM, diagnostics.LLM,
            tool_call="provider.result", provider="gemini_live",
            attempt=attempt, result="success", action_count=len(actions),
            elapsed_ms=round((time.monotonic() - started) * 1000, 2),
        )
        diagnostics.raw(
            diagnostics.FROM, diagnostics.LLM,
            {"event": "provider.response", "operation": "live.connect",
             "attempt": attempt, "model": model, "outcome": "success",
             "elapsed_ms": round((time.monotonic() - started) * 1000, 2),
             "actions": [action.model_dump(mode="json") for action in actions]},
            extra_secrets=(self.api_key,),
        )
        return actions

    async def generate(self, messages: list[dict[str, str]]) -> list[ToolAction]:
        try:
            if not self.request_fits(messages):
                raise ContextBudgetError("request exceeds context budget")
            async with asyncio.timeout(self.timeout_seconds):
                try:
                    return await self._complete(self.model, messages)
                except Exception as exc:
                    if (
                        isinstance(exc, ProviderError)
                        or _status_code(exc) != 429
                        or not self.fallback_model
                        or self.fallback_model == self.model
                    ):
                        raise
                    diagnostics.record(
                        "WARN", diagnostics.TO, diagnostics.LLM,
                        tool_call="provider.fallback", provider="gemini_live",
                        message="primary model rate limited; switching to fallback once",
                        primary_model=self.model, fallback_model=self.fallback_model,
                    )
                    return await self._complete(self.fallback_model, messages)
        except TimeoutError:
            diagnostics.record(
                "WARN", diagnostics.FROM, diagnostics.LLM,
                tool_call="provider.timeout", provider="gemini_live",
                result="provider_timeout",
                timeout_ms=round(self.timeout_seconds * 1000),
            )
            raise ProviderTimeoutError("Live API request timed out") from None
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001 - SDK and websocket failures must fail closed.
            raise ProviderError(
                f"Live API request failed ({type(exc).__name__}, status={_status_code(exc)})"
            ) from None


class OpenAICompatibleProvider:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        fallback_model: str | None = None,
        budget: RequestBudget | None = None,
        transient_retries: int = DEFAULT_TRANSIENT_RETRIES,
        fallback_on_transient: bool = False,
        deadline_seconds: float | None = None,
    ) -> None:
        if not model.strip():
            raise ProviderConfigurationError("LLM_MODEL must be configured")
        if not base_url.strip():
            raise ProviderConfigurationError("LLM_BASE_URL must be configured")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ProviderConfigurationError("LLM_TIMEOUT_SECONDS must be a positive finite number")
        if isinstance(transient_retries, bool) or not (
            isinstance(transient_retries, int) and 0 <= transient_retries <= MAX_TRANSIENT_RETRIES
        ):
            raise ProviderConfigurationError(
                f"LLM_TRANSIENT_RETRIES must be an integer from 0 to {MAX_TRANSIENT_RETRIES}"
            )
        if deadline_seconds is not None and (
            not math.isfinite(deadline_seconds) or deadline_seconds <= 0
        ):
            raise ProviderConfigurationError(
                "LLM_DEADLINE_SECONDS must be a positive finite number"
            )
        if base_url.rstrip("/") == DEFAULT_BASE_URL.rstrip("/") and not (api_key or "").strip():
            raise ProviderConfigurationError("LLM_API_KEY is required for the default cloud provider")
        self.model = model
        self.base_url = base_url
        self.fallback_model = (fallback_model or "").strip() or None
        self.timeout_seconds = timeout_seconds
        self.transient_retries = transient_retries
        self.fallback_on_transient = fallback_on_transient
        self.deadline_seconds = deadline_seconds
        self.budget = budget or RequestBudget(DEFAULT_CONTEXT_TOKENS, DEFAULT_OUTPUT_TOKENS)
        self._diagnostic_secrets = (api_key,) if api_key else ()
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key or "local-llm",
            timeout=timeout_seconds,
            max_retries=0,
        )

    @classmethod
    def from_environment(cls, *, deadline_seconds: float | None = None) -> OpenAICompatibleProvider:
        return cls(
            base_url=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL),
            model=os.getenv("LLM_MODEL", DEFAULT_MODEL),
            api_key=os.getenv("LLM_API_KEY") or None,
            timeout_seconds=duration_from_environment(
                "LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS
            ),
            fallback_model=os.getenv("LLM_FALLBACK_MODEL") or None,
            budget=RequestBudget.from_environment(),
            transient_retries=transient_retries_from_environment(),
            fallback_on_transient=(
                os.getenv("LLM_FALLBACK_TRANSIENT", "off").strip().lower()
                not in {"off", "false", "0"}
            ),
            deadline_seconds=deadline_seconds,
        )

    def request_fits(self, messages: list[dict[str, str]]) -> bool:
        request = {
            "model": max((self.model, self.fallback_model or ""), key=lambda m: len(json.dumps(m))),
            "messages": messages,
            "tools": _function_tools(),
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "max_tokens": self.budget.output_tokens,
        }
        return self.budget.fits(request, len(messages))

    async def _complete(
        self, model: str, messages: list[dict[str, str]], *, request_timeout: float | None = None
    ) -> ChatCompletion:
        tools = _function_tools()
        attempt = "primary" if model == self.model else "fallback"
        started = time.monotonic()
        diagnostics.record(
            "DEBUG", diagnostics.TO, diagnostics.LLM,
            tool_call="provider.attempt", provider="openai_compatible",
            attempt=attempt, model=model,
        )
        diagnostics.raw(
            diagnostics.TO, diagnostics.LLM,
            {"event": "provider.dispatch", "operation": "chat.completions.create",
             "attempt": attempt, "model": model, "messages": messages, "tools": tools},
            extra_secrets=self._diagnostic_secrets,
        )
        request_kwargs: dict[str, object] = {}
        if request_timeout is not None:
            # Retry attempts are capped to fit inside the shared generation deadline.
            request_kwargs["timeout"] = request_timeout
        try:
            completion = await self.client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                parallel_tool_calls=True,
                max_tokens=self.budget.output_tokens,
                **request_kwargs,
            )
        except (APIError, asyncio.CancelledError) as exc:
            outcome = (
                "provider_timeout" if isinstance(exc, APITimeoutError)
                else "cancelled" if isinstance(exc, asyncio.CancelledError)
                else "provider_error"
            )
            level = "DEBUG" if outcome == "cancelled" else _failure_level(exc)
            diagnostics.record(
                level, diagnostics.FROM, diagnostics.LLM,
                tool_call="provider.result", provider="openai_compatible",
                attempt=attempt, result=outcome,
                error_type=type(exc).__name__,
                status=getattr(exc, "status_code", None),
                elapsed_ms=round((time.monotonic() - started) * 1000, 2),
                **_provider_error_fields(exc),
            )
            diagnostics.raw(
                diagnostics.FROM, diagnostics.LLM,
                {"event": "provider.response", "operation": "chat.completions.create",
                 "attempt": attempt, "model": model, "outcome": outcome,
                 "error_type": type(exc).__name__,
                 "status": getattr(exc, "status_code", None),
                 **_provider_error_fields(exc),
                 "elapsed_ms": round((time.monotonic() - started) * 1000, 2)},
                extra_secrets=self._diagnostic_secrets,
            )
            raise
        except Exception as exc:
            diagnostics.record(
                "ERROR", diagnostics.FROM, diagnostics.LLM,
                tool_call="provider.result", provider="openai_compatible",
                attempt=attempt, result="provider_error",
                error_type=type(exc).__name__,
                elapsed_ms=round((time.monotonic() - started) * 1000, 2),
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
        for choice in response.get("choices", []):
            choice.get("message", {}).pop("refusal", None)
        diagnostics.raw(
            diagnostics.FROM, diagnostics.LLM,
            {"event": "provider.response", "operation": "chat.completions.create",
             "attempt": attempt, "model": model, "outcome": "success",
             "elapsed_ms": round((time.monotonic() - started) * 1000, 2), "body": response},
            extra_secrets=self._diagnostic_secrets,
        )
        diagnostics.record(
            "INFO", diagnostics.FROM, diagnostics.LLM,
            tool_call="provider.result", provider="openai_compatible",
            attempt=attempt, result="success",
            elapsed_ms=round((time.monotonic() - started) * 1000, 2),
        )
        return completion

    def _remaining_deadline_seconds(self, started: float) -> float | None:
        if self.deadline_seconds is None:
            return None
        return self.deadline_seconds - (time.monotonic() - started)

    async def _primary_completion(
        self, messages: list[dict[str, str]], started: float
    ) -> ChatCompletion:
        """Complete on the primary model with bounded retries for transient failures."""
        attempt = 0
        while True:
            extra_kwargs: dict[str, object] = {}
            if attempt and self.deadline_seconds is not None:
                remaining = self._remaining_deadline_seconds(started)
                capped = min(
                    self.timeout_seconds,
                    max(remaining - RETRY_TIMEOUT_RESERVE_SECONDS, 0.1),
                )
                if capped < self.timeout_seconds:
                    # Passed only when needed so subclasses overriding the legacy
                    # two-argument hook (e.g. replay's ScriptedProvider) keep working.
                    extra_kwargs["request_timeout"] = capped
            try:
                return await self._complete(self.model, messages, **extra_kwargs)
            except Exception as exc:
                if not _transient_retryable(exc):
                    raise
                backoff_s = min(
                    RETRY_BACKOFF_BASE_SECONDS * 2 ** attempt, RETRY_MAX_BACKOFF_SECONDS
                )
                remaining = self._remaining_deadline_seconds(started)
                reason = None
                if attempt >= self.transient_retries:
                    reason = "no_retries_left"
                elif remaining is not None and (
                    remaining < RETRY_MIN_REMAINING_SECONDS + backoff_s
                ):
                    reason = "deadline_budget"
                fields: dict[str, object] = {
                    "tool_call": "provider.retry",
                    "provider": "openai_compatible",
                    "model": self.model,
                    "retry_attempt": attempt + 1,
                    "error_class": _coarse_error_class(exc),
                    "status": getattr(exc, "status_code", None),
                }
                if remaining is not None:
                    fields["remaining_ms"] = round(remaining * 1000)
                if reason is not None:
                    diagnostics.record(
                        "INFO", diagnostics.TO, diagnostics.LLM,
                        result="skipped", reason=reason, **fields,
                    )
                    raise
                diagnostics.record(
                    "INFO", diagnostics.TO, diagnostics.LLM,
                    result="retrying", sleep_ms=round(backoff_s * 1000), **fields,
                )
                attempt += 1
                await asyncio.sleep(backoff_s)

    async def generate(self, messages: list[dict[str, str]]) -> list[ToolAction]:
        if not self.request_fits(messages):
            raise ContextBudgetError("request exceeds context budget")
        started = time.monotonic()
        try:
            try:
                completion = await self._primary_completion(messages, started)
            except RateLimitError:
                if not self.fallback_model or self.fallback_model == self.model:
                    raise
                diagnostics.record(
                    "WARN", diagnostics.TO, diagnostics.LLM,
                    tool_call="provider.fallback", provider="openai_compatible",
                    message="primary model rate limited; switching to fallback once",
                    primary_model=self.model, fallback_model=self.fallback_model,
                )
                completion = await self._complete(self.fallback_model, messages)
            except APIError as exc:
                if not (
                    _transient_retryable(exc)
                    and self.fallback_on_transient
                    and self.fallback_model
                    and self.fallback_model != self.model
                ):
                    raise
                diagnostics.record(
                    "WARN", diagnostics.TO, diagnostics.LLM,
                    tool_call="provider.fallback", provider="openai_compatible",
                    message="primary model transiently failed; switching to fallback once",
                    primary_model=self.model, fallback_model=self.fallback_model,
                    error_class=_coarse_error_class(exc),
                    status=getattr(exc, "status_code", None),
                )
                completion = await self._complete(self.fallback_model, messages)
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            if isinstance(exc, APITimeoutError):
                diagnostics.record(
                    "WARN", diagnostics.FROM, diagnostics.LLM,
                    tool_call="provider.timeout", provider="openai_compatible",
                    result="provider_timeout",
                    timeout_ms=round(self.timeout_seconds * 1000),
                )
                raise ProviderTimeoutError(
                    f"LLM request timed out after {self.timeout_seconds:.1f}s"
                ) from None
            raise ProviderError(
                f"LLM request failed ({type(exc).__name__}, status={status})"
            ) from None

        if not completion.choices:
            raise ProviderError("LLM returned an empty completion")
        if getattr(completion.choices[0], "finish_reason", None) == "length":
            raise ProviderError("LLM completion exceeded the output budget")
        message = completion.choices[0].message
        if not message.tool_calls:
            if getattr(message, "content", None) or getattr(message, "refusal", None):
                diagnostics.record(
                    "WARN", diagnostics.FROM, diagnostics.LLM,
                    tool_call="provider.output", provider="openai_compatible",
                    result="native_output", action_count=0,
                )
                raise ProviderError("LLM returned native output without executable tools")
            return []
        if len(message.tool_calls) > MAX_ACTIONS:
            raise ProviderError("LLM returned more actions than the protocol allows")

        actions: list[ToolAction] = []
        try:
            for tool_call in message.tool_calls:
                function = tool_call.function
                arguments = json.loads(function.arguments)
                action = _ACTION_ADAPTER.validate_python(arguments)
                if action.type != function.name:
                    raise ProviderError("Tool name does not match action type")
                actions.append(action)
            _ToolResponse(actions=actions)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ProviderError("LLM returned invalid tool arguments") from exc
        return actions
