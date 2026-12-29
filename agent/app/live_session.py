"""Round-local Live conversations; SDK contexts are owned by one dedicated task."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import AsyncExitStack, suppress
from typing import TYPE_CHECKING

from google import genai

from app import diagnostics
from app.protocol import MAX_ACTIONS
from app.provider import (
    ContextBudgetError,
    NativeOutputError,
    ProviderError,
    ProviderTimeoutError,
    ToolAction,
    _check_live_output,
    _has_native_output,
    _internal_error_fields,
    _live_function_declarations,
    _provider_error_fields,
    _status_code,
    _validated_live_actions,
)

if TYPE_CHECKING:
    from app.provider import GeminiLiveProvider


# Issue #236 drop-policy relaxation: only a clean transport break after input was sent may
# keep the provider's latest checkpoint for a later resume. Interruption, cancellation and
# protocol failures keep the conservative forget-everything rule.
_POST_SEND_PHASES = frozenset({"send_input", "receive", "tool_ack"})


class _TransportBreak(ProviderError):
    """The connection died underneath a sent turn; not a protocol or content failure."""


class GeminiLiveSession:
    """A bounded, in-memory conversation. Never share between rounds."""

    def __init__(self, owner: GeminiLiveProvider):
        self.owner = owner
        self.last_usage: dict[str, int] = {}
        self._system: str | None = None
        self._handle: str | None = None
        self._connection = None
        self._stack: AsyncExitStack | None = None
        self._reader: asyncio.Task | None = None
        self._worker: asyncio.Task | None = None
        self._events: asyncio.Queue = asyncio.Queue(maxsize=64)
        self._commands: asyncio.Queue = asyncio.Queue(maxsize=1)
        self._lock = asyncio.Lock()
        self._closed = False
        self._rotate = False
        self._retained = 0
        self._active_result: asyncio.Future | None = None
        self._model = owner.model
        self._phase = "idle"
        self._retain_on_stop = False
        self.connection_count = 0
        self._resume_seen = 0
        self._resume_stored = 0
        self._used_ids: set[str] = set()
        # Issue #242: per-turn phase waterfall (milliseconds between boundaries). Segments
        # finalize as each phase completes, so a failure or timeout line still shows what
        # elapsed and how long the still-open segment has been running.
        self._turn_ms: dict[str, float] = {}
        self._turn_started = 0.0
        self._seg_start = 0.0

    def _start_timings(self) -> None:
        """Reset the per-turn waterfall (#242); also called at command submission so a
        stall before the worker picks the command up stays measurable."""
        self._turn_ms = {}
        now = time.monotonic()
        self._turn_started = now
        self._seg_start = now

    def _close_timing(self, name: str) -> None:
        now = time.monotonic()
        self._turn_ms[name] = round((now - self._seg_start) * 1000, 2)
        self._seg_start = now

    def _timing_fields(self, *, active: bool = False) -> dict[str, object]:
        """Completed phase segments; with ``active``, also the partial duration of the
        still-open segment so a timeout attributes to the phase that was running."""
        fields: dict[str, object] = dict(self._turn_ms)
        if active:
            fields["active_ms"] = round((time.monotonic() - self._seg_start) * 1000, 2)
        return fields

    def _elapsed_ms(self) -> float:
        return round((time.monotonic() - self._turn_started) * 1000, 2)

    def _config(self, system: str, *, resume: bool = True) -> dict:
        return {
            "response_modalities": ["AUDIO"],
            "output_audio_transcription": {},
            "system_instruction": system,
            "tools": [{"function_declarations": _live_function_declarations()}],
            "max_output_tokens": self.owner.budget.output_tokens,
            "session_resumption": {"handle": self._handle if resume else None},
            "context_window_compression": {
                "trigger_tokens": self.owner.compression_trigger_tokens,
                "sliding_window": {"target_tokens": self.owner.compression_target_tokens},
            },
        }

    @staticmethod
    def _valid(messages: list[dict[str, str]]) -> bool:
        return (
            len(messages) >= 2
            and all(isinstance(m, dict) for m in messages)
            and messages[0].get("role") == "system"
            and messages[-1].get("role") == "user"
            and all(isinstance(m.get("content"), str) for m in messages)
            and all(m.get("role") in {"user", "assistant"} for m in messages[1:])
        )

    def _request(self, messages: list[dict[str, str]]) -> dict:
        return {
            "model": max(
                (self.owner.model, self.owner.fallback_model or ""),
                key=lambda model: len(json.dumps(model)),
            ),
            "config": self._config(
                messages[0]["content"], resume=self._system == messages[0]["content"]
            ),
            "input": {"text": messages[-1]["content"]},
        }

    def request_fits(self, messages: list[dict[str, str]]) -> bool:
        if not self._valid(messages):
            return False
        # Reserve a full compression trigger for provider-managed retained context.
        return (
            self.owner.budget.estimate(self._request(messages), 2)
            + self.owner.compression_trigger_tokens
            + self.owner.budget.output_tokens
            <= self.owner.budget.context_tokens
        )

    async def _drop(self, *, forget: bool = True, reason: str = "unspecified") -> None:
        # Issue #236: every teardown names its trigger and whether it destroyed a
        # stored resumption handle, so one production window can tell a provider
        # that never issues handles from a client that wipes them on failure.
        diagnostics.record(
            "DEBUG", diagnostics.LOCAL, diagnostics.AGENT,
            tool_call="provider.session", phase="teardown", result="dropped",
            reason=reason, forget=forget, had_handle=self._handle is not None,
        )
        if forget:
            self._handle = None
            self._retained = 0
            self._model = self.owner.model
            self._used_ids.clear()
        reader, self._reader = self._reader, None
        if reader is not None:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        stack, self._stack = self._stack, None
        self._connection = None
        if stack is not None:
            # Keep SDK context exit in its owning task, including timeout cleanup.
            with suppress(Exception):
                async with asyncio.timeout(min(1.0, self.owner.timeout_seconds)):
                    await stack.aclose()
        self._events = asyncio.Queue(maxsize=64)
        self._rotate = False

    def _invalidate_handle(self, when: str) -> None:
        """Forget a stored checkpoint deliberately; record it for issue #236."""
        if self._handle is not None:
            diagnostics.record(
                "DEBUG", diagnostics.LOCAL, diagnostics.AGENT,
                tool_call="provider.session", phase="resume", result="invalidated",
                when=when,
            )
            self._handle = None

    def _checkpoint_retainable(self) -> bool:
        """Issue #236 relaxation: a post-send failure may keep the checkpoint so a later
        tick resumes instead of re-uploading context. Pre-send and tool-ack invalidations
        already discarded anything older, so a stored handle here is always one this turn
        issued after its input was sent."""
        return (
            not self._closed
            and self._handle is not None
            and self._phase in _POST_SEND_PHASES
        )

    async def _read(self) -> None:
        diagnostics.context.set(None)
        try:
            while True:
                received = False
                async for event in self._connection.receive():
                    received = True
                    await self._events.put(event)
                if not received:
                    raise _TransportBreak("Live connection ended")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - never retain raw SDK exceptions.
            diagnostics.record(
                "WARN", diagnostics.FROM, diagnostics.LLM,
                tool_call="provider.session", phase="receive", result="disconnected",
                error_type=type(exc).__name__, status=_status_code(exc),
                **_provider_error_fields(exc),
            )
            await self._events.put(_TransportBreak("Live connection lost"))

    async def _open(self) -> None:
        stack = AsyncExitStack()
        self._stack = stack
        client = genai.Client(
            api_key=self.owner.api_key,
            enterprise=False,
            http_options={"api_version": "v1beta", "retry_options": {"attempts": 1}},
        )
        live_client = await stack.enter_async_context(client.aio)
        self._connection = await stack.enter_async_context(
            live_client.live.connect(model=self._model, config=self._config(self._system))
        )
        self.connection_count += 1
        diagnostics.record(
            "DEBUG", diagnostics.TO, diagnostics.LLM,
            tool_call="provider.session", phase="connect",
            result="resumed" if self._handle else "cold_start",
            resume_seen=self._resume_seen, resume_stored=self._resume_stored,
            # Issue #245: system-instruction size at connect -- shape-only evidence
            # for what makes up the cold-start token floor.
            system_bytes=len(self._system or ""),
        )
        self._reader = asyncio.create_task(self._read())

    async def _connect(self) -> None:
        try:
            await self._open()
        except Exception as exc:
            if (
                _status_code(exc) == 429
                and self.owner.fallback_model
                and self._model != self.owner.fallback_model
            ):
                await self._drop(reason="connect_429_fallback")
                self._model = self.owner.fallback_model
                diagnostics.record(
                    "WARN", diagnostics.TO, diagnostics.LLM,
                    tool_call="provider.session", phase="connect",
                    result="fallback", primary_model=self.owner.model,
                    fallback_model=self.owner.fallback_model, status=429,
                )
                await self._open()
            elif self._handle is not None and _status_code(exc) != 429:
                # Issue #236 relaxation: a retained checkpoint can be rejected or name a
                # gone session. Retry this turn once, cold, before failing it -- still one
                # user-visible request, and no input is sent until a connection exists.
                diagnostics.record(
                    "WARN", diagnostics.TO, diagnostics.LLM,
                    tool_call="provider.session", phase="connect",
                    result="stale_resume_cold_retry", status=_status_code(exc),
                    error_type=type(exc).__name__,
                )
                await self._drop(reason="stale_resume")
                await self._open()
            else:
                raise

    def _metadata(self, event) -> bool:
        update = getattr(event, "session_resumption_update", None)
        if update is not None:
            handle = getattr(update, "new_handle", None)
            resumable = getattr(update, "resumable", False) is True
            self._handle = (
                handle if resumable
                and isinstance(handle, str) and 0 < len(handle) <= 8192 else None
            )
            self._resume_seen += 1
            self._resume_stored += 1 if self._handle is not None else 0
            # Issue #236: record every checkpoint decision the provider makes --
            # its shape only, never the handle itself.
            diagnostics.record(
                "DEBUG", diagnostics.FROM, diagnostics.LLM,
                tool_call="provider.session", phase="resume",
                result=(
                    "stored" if self._handle is not None else
                    "ignored_not_resumable" if not resumable else
                    "ignored_invalid_handle"
                ),
                **({"handle_len": len(handle)} if isinstance(handle, str) else {}),
            )
        usage = getattr(event, "usage_metadata", None)
        if usage is not None:
            self.last_usage = {
                key: value for key in (
                    "prompt_token_count", "response_token_count", "total_token_count",
                    "cached_content_token_count", "tool_use_prompt_token_count",
                    "thoughts_token_count",
                )
                if type(value := getattr(usage, key, None)) is int and value >= 0
            }
        if getattr(event, "go_away", None) is not None:
            self._rotate = True
        content = getattr(event, "server_content", None)
        if getattr(event, "tool_call_cancellation", None) is not None or (
            content is not None and getattr(content, "interrupted", False)
        ):
            raise ProviderError("Live turn was interrupted or cancelled")
        return bool(content is not None and getattr(content, "turn_complete", False))

    def _log_stale_event(self, kind: str, call=None) -> None:
        # Issue #248: one shape-only WARN per event dropped by the prepare drain.
        # Function names are schema-level identifiers and safe to log; event
        # payloads, handles and player text never are (diagnostics tests).
        fields: dict[str, object] = {}
        if call is not None:
            names = [
                str(getattr(item, "name", "") or "?")
                for item in (getattr(call, "function_calls", None) or [])
            ]
            if names:
                fields["functions"] = ",".join(names)
        diagnostics.record(
            "WARN", diagnostics.FROM, diagnostics.LLM,
            tool_call="provider.session", phase=self._phase,
            result="stale_event_dropped", event_kind=kind, **fields,
        )

    async def _turn(self, messages: list[dict[str, str]]) -> list[ToolAction]:
        self._phase = "prepare"
        self._start_timings()
        system = messages[0]["content"]
        # Issue #241: a fresh session has no prior instruction to churn; the
        # guard keeps the first turn from logging a bogus system_changed
        # teardown that would inflate cold-start attribution.
        if self._system is not None and self._system != system:
            await self._drop(reason="system_changed")
        self._system = system
        # Issue #245: shape-only size diagnostics. content_bytes is the serialized
        # user message this turn actually sends; it is reported alongside usage so
        # send size can be correlated with prompt-token deltas without logging content.
        content_bytes = len(json.dumps(messages[-1]["content"], ensure_ascii=True))
        input_size = content_bytes + 128
        if (
            self._retained + self.owner.budget.estimate(self._request(messages), 2)
            + self.owner.budget.output_tokens > self.owner.budget.context_tokens
        ) or len(self._used_ids) + MAX_ACTIONS > 1024:
            # Reported prompt usage can prove compression savings; without it,
            # conservatively count bytes until the context safety cap, not trigger.
            await self._drop(reason="context_budget")
        if self._connection is not None:
            await asyncio.sleep(0)
            while not self._events.empty():
                event = self._events.get_nowait()
                if isinstance(event, Exception):
                    self._rotate = True
                    continue
                try:
                    complete = self._metadata(event)
                except ProviderError:
                    # Issue #248: a cancellation or interrupt surfacing between turns
                    # belongs to the turn that just ended. No input has been sent this
                    # tick yet, so it cannot describe this turn -- drop it with a WARN
                    # instead of spending the resume handle on an error the new request
                    # did not cause. Mid-turn receive stays fail-closed.
                    self._log_stale_event("cancelled")
                    continue
                call = getattr(event, "tool_call", None)
                if call is not None or complete:
                    # Issue #248: late tool calls / completions are stale for the same
                    # reason; their actions were already settled by the finished turn's
                    # receive loop. Drop, log, and let the tick proceed.
                    self._log_stale_event(
                        "tool_call" if call is not None else "turn_complete", call=call
                    )
                    continue
            if self._rotate:
                await self._drop(forget=self._handle is None, reason="go_away_rotate")
        self._close_timing("prepare_ms")
        # Connection attempts stay bounded -- a stale resume may cold-retry once inside
        # _connect -- and all of them happen before any input has been sent.
        if not self.request_fits(messages):
            raise ContextBudgetError("current Live request exceeds context budget")
        if self._connection is None:
            self._phase = "connect"
            await self._connect()
            self._close_timing("connect_ms")
        self.last_usage = {}
        self._phase = "send_input"
        # A previous completed turn's checkpoint cannot prove this turn was consumed.
        self._invalidate_handle("pre_send")
        await self._connection.send_realtime_input(text=messages[-1]["content"])
        self._close_timing("send_ms")
        actions: list[ToolAction] = []
        native_output = False
        awaiting_first_event = True
        seen = set(self._used_ids)
        ack_size = 0
        while True:
            self._phase = "receive"
            event = await self._events.get()
            if isinstance(event, Exception):
                raise event
            try:
                complete = self._metadata(event)
            except ProviderError:
                # Issue #262 (extends #248's stale-attribution rule into the receive
                # loop): a cancellation or interrupt arriving as this turn's first
                # event, without a completion signal of its own, is residue from the
                # previous turn's cycle -- nothing has been received for this turn,
                # and re-sending would risk duplicating an input that may already be
                # in flight. Drop it with a WARN and keep waiting; if nothing follows,
                # the existing receive timeout fails the turn (as a WARN that retains
                # the checkpoint, not a fail-closed teardown that forgets it).
                # A cancel carrying turn_complete really ends this turn, and any
                # cancel after content has been received stays fail-closed.
                content = getattr(event, "server_content", None)
                carries_completion = content is not None and (
                    getattr(content, "turn_complete", False)
                )
                if not awaiting_first_event or carries_completion:
                    raise
                self._log_stale_event("cancelled_after_send")
                continue
            if awaiting_first_event:
                self._close_timing("first_event_ms")
                awaiting_first_event = False
            native_output |= _has_native_output(event)
            tool_call = getattr(event, "tool_call", None)
            if tool_call is not None:
                calls = tool_call.function_calls
                if not calls:
                    raise ProviderError("Live API returned an empty tool call")
                proposed = _validated_live_actions(calls)
                ids = [getattr(call, "id", None) for call in calls]
                if (
                    any(
                        not isinstance(value, str) or not value or len(value) > 256 or value in seen
                        for value in ids
                    )
                    or len(set(ids)) != len(ids)
                    or len(actions) + len(proposed) > MAX_ACTIONS
                ):
                    raise ProviderError("Live API returned invalid or duplicate call IDs")
                seen.update(ids)
                self._phase = "tool_ack"
                self._invalidate_handle("tool_ack")
                responses = [
                    {"id": call.id, "name": call.name,
                     "response": {"status": "proposed, not executed"}}
                    for call in calls
                ]
                ack_size += len(json.dumps(responses, ensure_ascii=True)) + 64 * len(calls)
                await self._connection.send_tool_response(function_responses=responses)
                actions.extend(proposed)
            if complete:
                _check_live_output(actions, native_output, self.owner)
                self._used_ids = seen
                self._retained += (
                    input_size + self.owner.budget.output_tokens + ack_size + 128
                )
                if "prompt_token_count" in self.last_usage:
                    self._retained = (
                        self.last_usage["prompt_token_count"]
                        + self.last_usage.get(
                            "response_token_count", self.owner.budget.output_tokens
                        )
                        + self.last_usage.get("tool_use_prompt_token_count", 0)
                        + self.last_usage.get("thoughts_token_count", 0) + ack_size + 128
                    )
                self._close_timing("complete_ms")
                diagnostics.record(
                    "INFO", diagnostics.FROM, diagnostics.LLM,
                    tool_call="provider.live_turn", result="success",
                    action_count=len(actions),
                    usage="available" if self.last_usage else "unavailable",
                    elapsed_ms=self._elapsed_ms(),
                    request_bytes=content_bytes,
                    **self._timing_fields(),
                    **self.last_usage,
                )
                return actions

    async def _run(self) -> None:
        diagnostics.context.set(None)
        try:
            while True:
                messages, result, context = await self._commands.get()
                self._active_result = result
                started = time.monotonic()
                token = diagnostics.context.set(context)
                try:
                    actions = await self._turn(messages)
                except Exception as exc:  # noqa: BLE001 - SDK failures must fail closed.
                    # Issue #242 (#236 Q4): narration-only turns already logged their one
                    # WARN-with-counter via _check_live_output; skip the ERROR twin so that
                    # handled class of turn is not double-counted in production logs.
                    if not isinstance(exc, NativeOutputError):
                        diagnostics.record(
                            "ERROR" if not isinstance(exc, ProviderTimeoutError) else "WARN",
                            diagnostics.FROM, diagnostics.LLM,
                            tool_call="provider.session",
                            phase=self._phase, result="provider_error",
                            error_type=type(exc).__name__, status=_status_code(exc),
                            elapsed_ms=round((time.monotonic() - started) * 1000, 2),
                            **self._timing_fields(active=True),
                            **_provider_error_fields(exc),
                            **_internal_error_fields(exc),
                        )
                    # Issue #236 relaxation: only a clean transport break after input was
                    # sent may keep the checkpoint; everything else forgets as before.
                    retain = isinstance(exc, _TransportBreak) and self._checkpoint_retainable()
                    await self._drop(forget=not retain, reason=f"turn_error_{self._phase}")
                    if not result.done():
                        result.set_exception(ProviderError("Live session request failed"))
                else:
                    if not result.done():
                        result.set_result(actions)
                finally:
                    diagnostics.context.reset(token)
                self._active_result = None
        finally:
            if self._active_result is not None and not self._active_result.done():
                self._active_result.set_exception(ProviderError("Live session closed"))
            # Provider-timeout cleanup keeps a post-send checkpoint; every other exit forgets.
            await self._drop(
                forget=not (self._retain_on_stop and self._checkpoint_retainable()),
                reason="worker_exit",
            )

    async def generate(self, messages: list[dict[str, str]]) -> list[ToolAction]:
        async with self._lock:
            self.last_usage = {}
            if self._closed:
                raise ProviderError("Live session is closed")
            if not self.request_fits(messages):
                await self._stop()
                raise ContextBudgetError("current Live request exceeds context budget")
            if self._worker is None:
                self._worker = asyncio.create_task(self._run())
            result = asyncio.get_running_loop().create_future()
            context = {
                key: value for key, value in (diagnostics.context.get() or {}).items()
                if key in {"request_id", "round_id", "tick_id"}
            }
            self._start_timings()
            try:
                async with asyncio.timeout(self.owner.timeout_seconds):
                    await self._commands.put((
                        [dict(message) for message in messages], result, context
                    ))
                    return await result
            except (asyncio.CancelledError, TimeoutError) as exc:
                outcome = (
                    "provider_timeout" if isinstance(exc, TimeoutError) else "cancelled"
                )
                ctx = diagnostics.context.get()
                if ctx is not None:
                    ctx["provider_outcome"] = outcome
                diagnostics.record(
                    "WARN" if outcome == "provider_timeout" else "DEBUG",
                    diagnostics.FROM, diagnostics.LLM,
                    tool_call="provider.session",
                    phase=self._phase, result=outcome, error_type=type(exc).__name__,
                    timeout_ms=round(self.owner.timeout_seconds * 1000),
                    **self._timing_fields(active=True),
                )
                # Issue #236: a provider timeout keeps a post-send checkpoint for the next
                # tick to resume; cancellation and shutdown still discard stale work.
                await self._stop(retain_post_send=outcome == "provider_timeout")
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise ProviderTimeoutError("Live session timed out") from None

    async def _stop(self, *, retain_post_send: bool = False) -> None:
        # Issue #236: only provider timeouts set retain_post_send; cancellation, reset and
        # shutdown keep discarding stale work.
        self._retain_on_stop = retain_post_send
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.cancel()
        while not self._commands.empty():
            _, result, _ = self._commands.get_nowait()
            if not result.done():
                result.set_exception(ProviderError("Live session closed"))
        if worker is not None:
            await asyncio.gather(worker, return_exceptions=True)
        if not (self._retain_on_stop and self._checkpoint_retainable()):
            self._invalidate_handle("stopped")
            self._retained = 0

    async def aclose(self) -> None:
        self._closed = True
        await self._stop()
