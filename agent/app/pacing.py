"""Quota-aware pacing and failure backoff for provider turns (#257).

A production live round failed ~50% of turns with mid-stream transport drops
and zero HTTP 429s while the console's peak-input-TPM gauge pinballed against
its limit line: silent quota throttling. These guards keep the agent from
feeding that sawtooth by declining generations the provider would likely drop.

Two independent, optional components (``None`` disables each):

- :class:`TpmPacer` - a rolling one-minute admission window over *measured*
  input tokens. Each admitted turn reserves its estimated cost; turns that
  would push the window past ``budget_tokens`` are declined instead of sent.
  Gemini documents 65,000 input TPM for ``gemini-4-live`` on the free tier
  (aistudio rate-limit docs, confirmed 2026-12-28), but the production
  dashboard's limit line reads ~52-58K and bursts above it are dropped rather
  than rejected, so the default budget sits below the observed line. An empty
  window always admits (liveness guard): a turn larger than the budget would
  otherwise deadlock the agent, and pacing it to one-per-window is the best
  available duty cycle.
- :class:`FailureBreaker` - after ``threshold`` consecutive provider-side
  failures, declines new generations for an exponentially growing cooldown
  (``base_seconds``, doubling per extra consecutive failure, capped at
  ``max_seconds``) instead of spending quota on a doomed call every tick.

Estimates come from the Live session's last reported ``prompt_token_count``
(context moves little between turns), so a turn before a session's first usage
report passes through unreserved rather than guessing from byte counts. The
reservation is not settled against the real post-call usage; at current prompt
sizes relative to the budget this second-order error is not worth the state.
"""

import math
import os
import time
from collections import deque
from collections.abc import Callable

from app.provider import (
    ProviderConfigurationError,
    duration_from_environment,
)

# Documented gemini-4-live free-tier ceiling is 65,000 input TPM; production
# dashboards have shown enforcement nearer ~52K (and silent drops above it),
# so default below the observed line and let operators raise it (#257).
DEFAULT_TPM_BUDGET = 48_000
DEFAULT_TPM_WINDOW_SECONDS = 60.0
DEFAULT_BREAKER_THRESHOLD = 3
DEFAULT_BREAKER_BASE_SECONDS = 10.0
DEFAULT_BREAKER_MAX_SECONDS = 120.0


def measured_prompt_tokens(provider: object) -> int | None:
    """Last reported prompt size of a Live session provider, when available."""
    usage = getattr(provider, "last_usage", None)
    if isinstance(usage, dict):
        value = usage.get("prompt_token_count")
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


class TpmPacer:
    """Rolling one-minute admission window against an input-TPM budget."""

    def __init__(
        self,
        budget_tokens: int = DEFAULT_TPM_BUDGET,
        window_seconds: float = DEFAULT_TPM_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        if budget_tokens <= 0 or window_seconds <= 0 or not math.isfinite(window_seconds):
            raise ValueError("pacing budget and window must be positive")
        self.budget_tokens = budget_tokens
        self.window_seconds = window_seconds
        self._clock = clock
        self._admissions: deque[tuple[float, int]] = deque()

    def used(self) -> int:
        """Tokens reserved inside the current window (entries outside it drop)."""
        return sum(tokens for _, tokens in self._window())

    def admit(self, estimated_tokens: int) -> bool:
        """Reserve ``estimated_tokens`` unless the window would exceed budget.

        Declines without reserving when the turn must be paced. An empty window
        always admits so oversized turns are slowed to one per window instead
        of starving forever.
        """
        now = self._clock()
        entries = self._window(now)
        if entries and sum(tokens for _, tokens in entries) + estimated_tokens > self.budget_tokens:
            return False
        self._admissions.append((now, estimated_tokens))
        return True

    def _window(self, now: float | None = None) -> list[tuple[float, int]]:
        now = self._clock() if now is None else now
        while self._admissions and now - self._admissions[0][0] >= self.window_seconds:
            self._admissions.popleft()
        return list(self._admissions)


class FailureBreaker:
    """Exponential cooldown after consecutive provider-side failures (#257).

    ``context_budget_exceeded`` is deliberately absent: it is a local sizing
    problem, not provider distress, and backing off from it would only silence
    the agent without helping the provider.
    """

    FAILURE_OUTCOMES = frozenset({"provider_error", "provider_timeout", "generation_deadline"})

    def __init__(
        self,
        threshold: int = DEFAULT_BREAKER_THRESHOLD,
        base_seconds: float = DEFAULT_BREAKER_BASE_SECONDS,
        max_seconds: float = DEFAULT_BREAKER_MAX_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        if threshold <= 0 or base_seconds <= 0 or max_seconds < base_seconds:
            raise ValueError("breaker threshold positive; backoff range ordered")
        self.threshold = threshold
        self.base_seconds = base_seconds
        self.max_seconds = max_seconds
        self._clock = clock
        self.consecutive = 0
        self._blocked_until = 0.0

    def note_success(self) -> None:
        self.consecutive = 0
        self._blocked_until = 0.0

    def note_failure(self) -> float | None:
        """Record a failure; return the cooldown just applied, or ``None`` below threshold."""
        self.consecutive += 1
        if self.consecutive < self.threshold:
            return None
        exponent = min(self.consecutive - self.threshold, 16)
        backoff = min(self.base_seconds * 2.0**exponent, self.max_seconds)
        self._blocked_until = self._clock() + backoff
        return backoff

    def cooldown_remaining(self) -> float:
        return max(0.0, self._blocked_until - self._clock())


def _non_negative_integer_from_environment(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        raise ProviderConfigurationError(f"{name} must be a non-negative integer") from None
    if value < 0:
        raise ProviderConfigurationError(f"{name} must be a non-negative integer")
    return value


def pacing_from_environment() -> tuple[TpmPacer | None, FailureBreaker | None]:
    """Build the pacing guards from ``LLM_*`` environment variables (#257).

    ``LLM_TPM_BUDGET=0`` disables the TPM pacer and ``LLM_BREAKER_THRESHOLD=0``
    disables the failure breaker. Invalid values raise
    ``ProviderConfigurationError`` at startup, like the other ``LLM_*`` knobs.
    """
    budget = _non_negative_integer_from_environment("LLM_TPM_BUDGET", DEFAULT_TPM_BUDGET)
    window = duration_from_environment("LLM_TPM_WINDOW_SECONDS", DEFAULT_TPM_WINDOW_SECONDS)
    threshold = _non_negative_integer_from_environment(
        "LLM_BREAKER_THRESHOLD", DEFAULT_BREAKER_THRESHOLD
    )
    base = duration_from_environment("LLM_BREAKER_BASE_SECONDS", DEFAULT_BREAKER_BASE_SECONDS)
    maximum = duration_from_environment("LLM_BREAKER_MAX_SECONDS", DEFAULT_BREAKER_MAX_SECONDS)
    pacer = TpmPacer(budget, window) if budget > 0 else None
    breaker = FailureBreaker(threshold, base, maximum) if threshold > 0 else None
    return pacer, breaker
