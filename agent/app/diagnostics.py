"""Human-readable application logging controlled by the LOG_LEVEL environment variable.

Every record is one bounded, sanitized, single line:

    {ISO-8601 UTC timestamp} {LEVEL}: {TO|FROM|--} ({TGS|LLM|AGENT}) - {tool call} {message summary} {fields}

* ``TO (TGS)`` / ``FROM (TGS)``: traffic between the game server and the agent.
* ``TO (LLM)`` / ``FROM (LLM)``: requests to and responses from the model provider.
* ``-- (AGENT)``: agent-internal lifecycle and guard decisions.

``LOG_LEVEL`` (default ``INFO``) selects the lowest level that is printed:

* ``DEBUG`` - everything below, plus raw JSON of message payloads.
* ``INFO``  - every message sent or received successfully, plus below.
* ``WARN``  - fallback switches, provider timeouts, suppressed or dropped output.
* ``ERROR`` - startup failures, LLM or TGS unavailability, crashes.
"""

import html
import json
import math
import os
import re
from contextvars import ContextVar
from datetime import UTC, datetime
from urllib.parse import quote, quote_plus, urlsplit, urlunsplit

LEVELS = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40}
DEFAULT_LEVEL = "INFO"
TO = "TO"
FROM = "FROM"
LOCAL = "--"
TGS = "TGS"
LLM = "LLM"
AGENT = "AGENT"
MAX_LINE_CHARS = 16384
MAX_TEXT_CHARS = 240
MAX_DEPTH = 64
REDACTED = "[REDACTED]"

# Request-scoped plumbing only (request/round/tick ids for traffic reports and the
# Live session worker). Deliberately NOT part of the printed line format.
context: ContextVar[dict | None] = ContextVar("agent_log_context", default=None)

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


def log_level() -> str:
    """Return the effective minimum level name for the LOG_LEVEL environment."""
    value = os.getenv("LOG_LEVEL", DEFAULT_LEVEL).strip().upper()
    if value == "WARNING":
        value = "WARN"
    return value if value in LEVELS else DEFAULT_LEVEL


def _enabled(level: str) -> bool:
    return LEVELS[level] >= LEVELS[log_level()]


def _status_level(status: object) -> str:
    """HTTP-style level selection: a failed or missing response warns, otherwise info."""
    return "WARN" if not isinstance(status, int) or status >= 400 else "INFO"


def _timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _sanitize_url(match: re.Match) -> str:
    try:
        parts = urlsplit(match.group())
        host = parts.netloc.rsplit("@", 1)[-1]
        netloc = f"{REDACTED}@{host}" if "@" in parts.netloc else host
        return urlunsplit((parts.scheme, netloc, parts.path, REDACTED if parts.query else "", "")) + (
            f"#{REDACTED}" if parts.fragment else ""
        )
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


def _clean_text(value: object) -> str:
    """Collapse a sanitized value to a bounded, single-line, quoted string."""
    safe = sanitize(value)
    if not isinstance(safe, str):
        safe = json.dumps(safe, ensure_ascii=True)
    safe = " ".join(safe.split())
    if len(safe) > MAX_TEXT_CHARS:
        safe = safe[: MAX_TEXT_CHARS - 3] + "..."
    return json.dumps(safe, ensure_ascii=True)


def _encoded_field(value: object) -> str | None:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)) and abs(value) <= 10**15 and (
        not isinstance(value, float) or math.isfinite(value)
    ):
        return str(value)
    if isinstance(value, str):
        return _clean_text(value)
    return None


def record(
    level: str,
    direction: str,
    peer: str,
    *,
    tool_call: str | None = None,
    message: object | None = None,
    **fields: object,
) -> None:
    """Print one human-readable line: timestamp, LEVEL, direction, peer, details."""
    level = level.upper() if isinstance(level, str) else ""
    if level == "WARNING":
        level = "WARN"
    if level not in LEVELS:
        level = DEFAULT_LEVEL
    if not _enabled(level):
        return

    parts: list[str] = []
    if tool_call:
        parts.append(str(tool_call))
    if message is not None:
        parts.append(_clean_text(message))
    for key, value in fields.items():
        encoded = _encoded_field(value)
        if encoded is not None:
            parts.append(f"{key}={encoded}")

    line = f"{_timestamp()} {level}: {direction} ({peer})"
    if parts:
        line += " - " + " ".join(parts)
    if len(line) > MAX_LINE_CHARS:
        line = line[: MAX_LINE_CHARS - 3] + "..."
    print(line, flush=True)


def raw(direction: str, peer: str, value: object, extra_secrets: tuple[str, ...] = ()) -> None:
    """Print a DEBUG-only, sanitized raw JSON payload of a message body."""
    if not _enabled("DEBUG"):
        return
    safe = sanitize(value, extra_secrets)
    encoded = json.dumps(safe, ensure_ascii=True, separators=(",", ":"))
    if len(encoded) > MAX_LINE_CHARS:
        envelope: dict[str, object] = {
            "truncated": True,
            "preview": encoded[: MAX_LINE_CHARS // 8],
        }
        # Keep the record's identity when the payload carries one, so truncated
        # DEBUG lines remain distinguishable from other raw records.
        if isinstance(safe, dict) and isinstance(safe.get("event"), str):
            envelope["event"] = safe["event"]
        encoded = json.dumps(envelope, ensure_ascii=True, separators=(",", ":"))
    print(f"{_timestamp()} DEBUG: {direction} ({peer}) - {encoded}", flush=True)