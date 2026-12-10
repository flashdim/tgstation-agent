"""Bounded, redacted application diagnostics for container stdout."""

import contextvars
import html
import json
import math
import os
import re
from datetime import UTC, datetime
from urllib.parse import quote, quote_plus, urlsplit, urlunsplit

context: contextvars.ContextVar[dict | None] = contextvars.ContextVar("diagnostics", default=None)
MAX_RECORD_CHARS = 32768
MAX_REQUEST_RECORD_CHARS = 131072
MAX_SUMMARY_CHARS = 4096
MAX_DEPTH = 64
REDACTED = "[REDACTED]"
_SUMMARY_FIELDS = {
    "source",
    "channel",
    "speaker",
    "result",
    "attempt",
    "provider",
    "phase",
    "elapsed_ms",
    "timeout_ms",
    "action_count",
    "event_count",
    "evicted_turns",
    "status",
    "request_id",
    "round_id",
    "tick_id",
    "response_tick_id",
    "action_index",
    "error_type",
    "reason",
    "usage",
    "prompt_token_count",
    "response_token_count",
    "total_token_count",
    "cached_content_token_count",
    "tool_use_prompt_token_count",
    "thoughts_token_count",
    "estimated_total",
    "context_limit",
    "output_reserve",
}
_SUMMARY_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,63}$")
_SUMMARY_TEXT = re.compile(r"^[\w][\w .:/@+-]{0,127}$", re.UNICODE)
_SENSITIVE_KEY = re.compile(
    r"authorization|api[_-]?key|token|password|passwd|secret|credential", re.IGNORECASE
)
_SECRET_FIELD = (
    r"[\w-]*(?:authorization|api[_-]?key|token|password|passwd|secret|credential)"
)
_URL = re.compile(r"https?://[^\s\"<>\\]+", re.IGNORECASE)
_INLINE_SECRET = re.compile(
    rf"""(?i)(?<![\w-])({_SECRET_FIELD})["']?\s*[:=]\s*"""
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|"""
    r"""(?:bearer|basic)\s+[^\s,;\"'&}]+|[^\s,;\"'&}]+)"""
)
_ESCAPED_SENSITIVE_FIELD = re.compile(
    rf"""(?i)\\["']({_SECRET_FIELD})\\["']\s*:"""
)


def _verbosity() -> str:
    value = os.getenv("LLM_DIAGNOSTICS", "summary").strip().lower()
    if value in {"on", "true", "1"}:
        return "on"
    if value in {"off", "false", "0"}:
        return "off"
    return "summary"


def _summary_string(field: str, value: str) -> str | None:
    safe = sanitize(value)
    if not isinstance(safe, str):
        return None
    if safe == REDACTED:
        return safe
    pattern = _SUMMARY_TOKEN if field in {"reason", "error_type"} else _SUMMARY_TEXT
    if not pattern.fullmatch(safe):
        return None
    return safe


def summary(event: str, *, level: str = "INFO", **fields: object) -> None:
    """Write one bounded, human-readable diagnostic line containing safe metadata only."""
    if _verbosity() == "off":
        return

    level = level.upper() if isinstance(level, str) else "INFO"
    if fields.get("result") == "provider_error" and level == "INFO":
        level = "WARN"
    if level == "WARNING":
        level = "WARN"
    if level not in {"INFO", "WARN", "ERROR"}:
        level = "INFO"

    safe_event = _summary_string("event", event)
    if safe_event is None:
        safe_event = "diagnostic"

    values = {
        key: value
        for key, value in (context.get() or {}).items()
        if key in {"request_id", "round_id", "tick_id"}
    }
    values.update({key: value for key, value in fields.items() if key in _SUMMARY_FIELDS})

    parts: list[str] = []
    for key, value in values.items():
        if isinstance(value, str):
            safe_value = _summary_string(key, value)
            if safe_value is None:
                continue
            encoded = json.dumps(safe_value, ensure_ascii=True)
        elif isinstance(value, bool):
            encoded = str(value).lower()
        elif (
            isinstance(value, (int, float))
            and abs(value) <= 10**15
            and (not isinstance(value, float) or math.isfinite(value))
        ):
            encoded = str(value)
        else:
            continue
        parts.append(f"{key}={encoded}")

    timestamp = datetime.now(UTC).isoformat(timespec="milliseconds")
    timestamp = timestamp.replace("+00:00", "Z")
    line = f"{timestamp} {level} {safe_event}"
    if parts:
        line += " " + " ".join(parts)
    if len(line) > MAX_SUMMARY_CHARS:
        line = line[: MAX_SUMMARY_CHARS - 3] + "..."
    print(line, flush=True)


def _sanitize_url(match: re.Match) -> str:
    try:
        parts = urlsplit(match.group())
        host = parts.netloc.rsplit("@", 1)[-1]
        netloc = f"{REDACTED}@{host}" if "@" in parts.netloc else host
        return urlunsplit(
            (parts.scheme, netloc, parts.path, REDACTED if parts.query else "", "")
        ) + (f"#{REDACTED}" if parts.fragment else "")
    except ValueError:
        return REDACTED


def sanitize(value: object, extra_secrets: tuple[str, ...] = ()) -> object:
    secrets = {os.getenv("AGENT_TOKEN", ""), os.getenv("LLM_API_KEY", ""), *extra_secrets}
    variants = set()
    for secret in secrets:
        if secret:
            forms = (secret, quote(secret, safe=""), quote_plus(secret), html.escape(secret))
            for form in forms:
                variants.add(form)
                variants.add(json.dumps(form, ensure_ascii=True)[1:-1])
                variants.add(json.dumps(form, ensure_ascii=False)[1:-1])

    def clean(item: object, depth: int = 0) -> object:
        if depth > MAX_DEPTH:
            return "[maximum diagnostic depth exceeded]"
        if isinstance(item, dict):
            return {
                clean(str(key), depth + 1): REDACTED
                if _SENSITIVE_KEY.search(str(key))
                and not (key in {"max_tokens", "max_output_tokens"} and type(val) is int)
                else clean(val, depth + 1)
                for key, val in item.items()
            }
        if isinstance(item, (list, tuple)):
            return [clean(val, depth + 1) for val in item]
        if isinstance(item, str):
            # Prompts and tool arguments often contain JSON encoded inside a string.
            if item.lstrip().startswith(("{", "[")):
                try:
                    nested = json.loads(item)
                except (ValueError, RecursionError):
                    pass
                else:
                    if isinstance(nested, (dict, list)):
                        return json.dumps(
                            clean(nested, depth + 1), ensure_ascii=True, separators=(",", ":")
                        )
            text = item
            for secret in sorted(variants, key=len, reverse=True):
                text = text.replace(secret, REDACTED)
            text = html.unescape(text)
            text = _URL.sub(_sanitize_url, text)
            if _ESCAPED_SENSITIVE_FIELD.search(text):
                return "[embedded escaped sensitive data omitted]"
            return _INLINE_SECRET.sub(lambda m: f"{m.group(1)}={REDACTED}", text)
        if item is None or isinstance(item, (bool, int, float)):
            return item
        return f"[{type(item).__name__}]"

    return clean(value)


def emit(event: str, *, extra_secrets: tuple[str, ...] = (), **fields: object) -> None:
    if _verbosity() != "on":
        return
    record = {"event": event, **(context.get() or {}), **fields}
    safe = sanitize(record, extra_secrets)
    encoded = json.dumps(safe, ensure_ascii=True, separators=(",", ":"))
    max_chars = MAX_REQUEST_RECORD_CHARS if event == "provider.request.error" else MAX_RECORD_CHARS
    if len(encoded) > max_chars:
        encoded = json.dumps(
            {
                "event": event,
                "request_id": (context.get() or {}).get("request_id"),
                "truncated": True,
                "preview": encoded[: max_chars // 8],
            },
            ensure_ascii=True,
            separators=(",", ":"),
        )
    print(encoded, flush=True)
