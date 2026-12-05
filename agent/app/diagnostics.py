"""Bounded, redacted application diagnostics for container stdout."""

import contextvars
import html
import json
import os
import re
from urllib.parse import quote, quote_plus, urlsplit, urlunsplit

context: contextvars.ContextVar[dict | None] = contextvars.ContextVar("diagnostics", default=None)
MAX_RECORD_CHARS = 32768
MAX_DEPTH = 64
REDACTED = "[REDACTED]"
_SENSITIVE_KEY = re.compile(
    r"authorization|api[_-]?key|token|password|passwd|secret|credential|event[_-]?id",
    re.IGNORECASE,
)
_EVENT_ID_ATTRIBUTE = re.compile(r"""(?i)(\bevent_id\s*=\s*)(["'])(.*?)\2""")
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
            text = _EVENT_ID_ATTRIBUTE.sub(lambda m: f'{m.group(1)}"{REDACTED}"', text)
            text = _URL.sub(_sanitize_url, text)
            if _ESCAPED_SENSITIVE_FIELD.search(text):
                return "[embedded escaped sensitive data omitted]"
            return _INLINE_SECRET.sub(lambda m: f"{m.group(1)}={REDACTED}", text)
        if item is None or isinstance(item, (bool, int, float)):
            return item
        return f"[{type(item).__name__}]"

    return clean(value)


def emit(event: str, *, extra_secrets: tuple[str, ...] = (), **fields: object) -> None:
    if os.getenv("LLM_DIAGNOSTICS", "on").lower() in {"off", "false", "0"}:
        return
    record = {"event": event, **(context.get() or {}), **fields}
    safe = sanitize(record, extra_secrets)
    encoded = json.dumps(safe, ensure_ascii=True, separators=(",", ":"))
    if len(encoded) > MAX_RECORD_CHARS:
        encoded = json.dumps(
            {
                "event": event,
                "request_id": (context.get() or {}).get("request_id"),
                "truncated": True,
                "preview": encoded[: MAX_RECORD_CHARS // 8],
            },
            ensure_ascii=True,
            separators=(",", ":"),
        )
    print(encoded, flush=True)
