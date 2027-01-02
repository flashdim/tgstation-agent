"""Quota-aware pacing and failure backoff for provider turns (#257).

A production live round failed ~50% of turns with mid-stream transport drops
and zero HTTP 429s while the console's peak-input-TPM gauge pinballed against
its limit line: silent quota throttling. These guards keep the agent from
feeding that sawtooth by declining generations the provider would likely drop.

Two independent, optional components (``None`` disables each):

- :class:`TpmPacer` - a rolling one-minute admission window over *measured*
  input tokens, reserved net of cached content and settled against each
  turn's post-call usage (issue #259). Each admitted turn reserves its
  estimated cost; turns that would push the window past ``budget_tokens``
  are declined instead of sent. Reservation semantics are selectable via
  ``LLM_TPM_RESERVE_MODE``: ``marginal`` (default) reserves each turn's
  measured net prompt scaled by ``LLM_TPM_BILLING_RATIO`` (#266) — the
  console's TPM meter has read well below net-of-cached on every round so far
  (~18K peak for ~40-50K-net cached turns, and even two admitted turns in one
  minute peaked at 18K), consistent with Google counting input after its own
  compression/dedup rather than billing the reported usage fields. #261's
  growth-based prediction was superseded: cache-hit churn (cached counts
  swinging 2-10K between turns) inflated its reservation prediction and wedged
  the pacer at one turn per minute. ``net`` keeps the conservative
  cumulative semantics — reserve the full net prompt each turn, ratio ignored —
  if enforcement is ever observed to bill as the raw usage fields suggest.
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

Estimates come from the Live session's last reported usage (context moves
little between turns): the measured prompt minus ``cached_content_token_count``,
because production TPM gauges have read well below raw ``prompt_token_count`` on
every turn reporting cached content (issue #259). A turn before a session's first
usage report passes through unreserved rather than guessing from byte counts, and
each admission is re-priced against the turn's real measured cost when it
completes, so a growing context does not drift under-counted. Failed turns keep
their estimate: they may still have consumed quota.
"""

import math
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from app.provider import (
    ProviderConfigurationError,
    duration_from_environment,
)

# Reservation semantics for one turn's window charge (#259): marginal books
# the input growth a turn adds (full context once per session); net reserves
# the full measured net prompt every turn.
RESERVE_MODE_MARGINAL = "marginal"
RESERVE_MODE_NET = "net"
RESERVE_MODES = frozenset({RESERVE_MODE_MARGINAL, RESERVE_MODE_NET})
DEFAULT_TPM_RESERVE_MODE = RESERVE_MODE_MARGINAL

# Operator-calibrated fraction of the measured net-of-cached prompt that
# Google's TPM meter actually counts (#266): calibrated 2026-12-29 against a
# live round-start storm — 0.25 under-reserved cold-cache turns and invited
# mid-stream drops, while 0.4 reserves a ~48K-net turn near its true billed
# cost without throttling the burst. Tune from the console; 1.0 reproduces
# the raw-usage reservation, and ``net`` mode ignores this knob.
DEFAULT_TPM_BILLING_RATIO = 0.4

# Documented gemini-4-live free-tier ceiling is 65,000 input TPM; production
# dashboards have shown enforcement nearer ~52-60K (and silent drops above it).
# Calibrated 2026-12-29: reservations now scale with the billing ratio rather
# than approximating billed cost, so a higher window is safe — the storm-tested
# 87,000 caps round-start bursts while leaving steady-state turns ample room
# (#257, #266). Let operators tune it from the console gauge.
DEFAULT_TPM_BUDGET = 87_000
DEFAULT_TPM_WINDOW_SECONDS = 60.0
DEFAULT_BREAKER_THRESHOLD = 3
DEFAULT_BREAKER_BASE_SECONDS = 10.0
DEFAULT_BREAKER_MAX_SECONDS = 120.0


def _non_negative_usage_field(usage: dict, name: str) -> int | None:
    value = usage.get(name)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def estimated_turn_tokens(provider: object) -> int | None:
    """Pacer cost estimate for the next turn of a Live session provider.

    The measured prompt minus cached content (#259): production TPM gauges read
    well below raw ``prompt_token_count`` on turns reporting a
    ``cached_content_token_count``, so reserving the raw figure overbooks the
    window by 2-18K tokens per turn and declines turns with real headroom. An
    absent or unusable cached count falls back to the full prompt; no usable
    prompt returns ``None`` (the unreserved pass-through at session start).
    """
    usage = getattr(provider, "last_usage", None)
    if not isinstance(usage, dict):
        return None
    prompt = _non_negative_usage_field(usage, "prompt_token_count")
    if not prompt:
        return None
    cached = _non_negative_usage_field(usage, "cached_content_token_count") or 0
    return max(prompt - cached, 0)


@dataclass
class Admission:
    """One reserved window entry; :meth:`TpmPacer.settle` re-prices it (#259)."""

    at: float
    tokens: int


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
        self._admissions: deque[Admission] = deque()

    def used(self) -> int:
        """Tokens reserved inside the current window (entries outside it drop)."""
        return sum(item.tokens for item in self._window())

    def admit(self, estimated_tokens: int) -> Admission | None:
        """Reserve ``estimated_tokens`` unless the window would exceed budget.

        Declines without reserving when the turn must be paced. An empty window
        always admits so oversized turns are slowed to one per window instead
        of starving forever. The returned :class:`Admission` is the turn's
        window entry; hand it to :meth:`settle` once the real cost is known.
        """
        now = self._clock()
        entries = self._window(now)
        if entries and sum(item.tokens for item in entries) + estimated_tokens > self.budget_tokens:
            return None
        admission = Admission(at=now, tokens=estimated_tokens)
        self._admissions.append(admission)
        return admission

    def settle(self, admission: Admission | None, measured_tokens: int) -> None:
        """Re-price a reservation with the turn's real measured cost (#259).

        Settlements for admissions that already aged out of the window are
        harmless no-ops: the entry is detached from the deque and can no longer
        affect any admission decision. Non-integer or negative measurements are
        ignored rather than zeroing a reservation on garbage; failed turns never
        settle and keep their (conservative) estimate.
        """
        if admission is None:
            return
        if isinstance(measured_tokens, bool) or not isinstance(measured_tokens, int):
            return
        if measured_tokens < 0:
            return
        admission.tokens = measured_tokens

    def _window(self, now: float | None = None) -> list[Admission]:
        now = self._clock() if now is None else now
        while self._admissions and now - self._admissions[0].at >= self.window_seconds:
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


def pacing_from_environment(
) -> tuple[TpmPacer | None, FailureBreaker | None, str, float]:
    """Build the pacing guards from ``LLM_*`` environment variables (#257).

    ``LLM_TPM_BUDGET=0`` disables the TPM pacer and ``LLM_BREAKER_THRESHOLD=0``
    disables the failure breaker. ``LLM_TPM_RESERVE_MODE`` selects the
    per-turn reservation semantics (``marginal`` or ``net``, #259) and
    ``LLM_TPM_BILLING_RATIO`` scales marginal reservations to what the
    console's TPM meter appears to count (#266). Invalid values raise
    ``ProviderConfigurationError`` at startup, like the other ``LLM_*`` knobs.
    """
    budget = _non_negative_integer_from_environment("LLM_TPM_BUDGET", DEFAULT_TPM_BUDGET)
    window = duration_from_environment("LLM_TPM_WINDOW_SECONDS", DEFAULT_TPM_WINDOW_SECONDS)
    threshold = _non_negative_integer_from_environment(
        "LLM_BREAKER_THRESHOLD", DEFAULT_BREAKER_THRESHOLD
    )
    base = duration_from_environment("LLM_BREAKER_BASE_SECONDS", DEFAULT_BREAKER_BASE_SECONDS)
    maximum = duration_from_environment("LLM_BREAKER_MAX_SECONDS", DEFAULT_BREAKER_MAX_SECONDS)
    mode = os.getenv("LLM_TPM_RESERVE_MODE", DEFAULT_TPM_RESERVE_MODE).strip().lower()
    if mode not in RESERVE_MODES:
        raise ProviderConfigurationError(
            f"LLM_TPM_RESERVE_MODE must be one of {sorted(RESERVE_MODES)}"
        )
    ratio_text = os.getenv("LLM_TPM_BILLING_RATIO", str(DEFAULT_TPM_BILLING_RATIO)).strip()
    try:
        ratio = float(ratio_text)
    except ValueError:
        raise ProviderConfigurationError(
            "LLM_TPM_BILLING_RATIO must be a number in (0, 1]"
        ) from None
    if not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise ProviderConfigurationError(
            "LLM_TPM_BILLING_RATIO must be a number in (0, 1]"
        )
    pacer = TpmPacer(budget, window) if budget > 0 else None
    breaker = FailureBreaker(threshold, base, maximum) if threshold > 0 else None
    return pacer, breaker, mode, ratio
