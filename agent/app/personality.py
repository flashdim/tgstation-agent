"""Bounded deterministic personality profiles for per-round sessions."""

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class PersonalityProfile:
    profile_id: str
    tone: str
    formality: str
    verbosity: str
    humor: str
    quirk: str


_PROFILES = (
    PersonalityProfile("calm-advisor", "calm", "formal", "concise", "none", "plain-spoken"),
    PersonalityProfile("warm-neighbor", "warm", "casual", "balanced", "light", "encouraging"),
    PersonalityProfile("dry-analyst", "measured", "formal", "concise", "dry", "observant"),
    PersonalityProfile("curious-guide", "curious", "neutral", "balanced", "light", "inquisitive"),
    PersonalityProfile("bright-coordinator", "upbeat", "neutral", "concise", "light", "supportive"),
    PersonalityProfile("steady-operator", "steady", "neutral", "concise", "none", "practical"),
    PersonalityProfile("gentle-scholar", "thoughtful", "formal", "balanced", "none", "reflective"),
    PersonalityProfile("wry-companion", "wry", "casual", "concise", "dry", "understated"),
)


def profile_for_round(seed: bytes, round_id: str | None) -> PersonalityProfile:
    """Choose one stable profile from a service seed and the session's round ID."""
    round_key = b"<no-round-id>" if round_id is None else round_id.encode("utf-8", "surrogatepass")
    digest = hashlib.sha256(seed + b"\0" + round_key).digest()
    return _PROFILES[int.from_bytes(digest[:8], "big") % len(_PROFILES)]
