"""HTTP API for the tgstation LLM agent."""

import json
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app import diagnostics, traffic_report
from app.pacing import pacing_from_environment
from app.protocol import MAX_PAYLOAD_BYTES, ResetRequest, ResetResponse, TickRequest, TickResponse
from app.provider import (
    DEFAULT_TIMEOUT_SECONDS,
    GeminiLiveProvider,
    OpenAICompatibleProvider,
    ProviderConfigurationError,
    duration_from_environment,
    tool_names,
    tool_schema_bytes,
)
from app.service import (
    GENERATION_DEADLINE_SECONDS,
    AgentService,
    SessionCapacityError,
    SessionStore,
    TickConflictError,
    is_automated_broadcast,
)


def _log_boot(provider: GeminiLiveProvider | OpenAICompatibleProvider) -> None:
    diagnostics.record(
        "INFO", diagnostics.LOCAL, diagnostics.AGENT,
        tool_call="agent.boot", message="LLM provider ready",
        log_level=diagnostics.log_level(),
        model=provider.model,
        fallback_model=provider.fallback_model or "none",
        endpoint=provider.base_url,
        timeout_seconds=provider.timeout_seconds,
    )
    names = tool_names()
    diagnostics.record(
        "INFO", diagnostics.LOCAL, diagnostics.AGENT,
        tool_call="agent.tools", message="LLM tool definitions ready",
        tools=len(names),
        definitions_bytes=tool_schema_bytes(),
        **{f"tool_{index:02d}": name for index, name in enumerate(names)},
    )


@asynccontextmanager
async def lifespan(application: FastAPI):
    if application.state.sessions._closed:
        application.state.sessions = SessionStore()
    try:
        yield
    finally:
        await application.state.sessions.aclose()


app = FastAPI(title="tgstation-agent", lifespan=lifespan)
app.state.sessions = SessionStore()
bearer_scheme = HTTPBearer(auto_error=False)


def _safe_speaker(value: str | None) -> str | None:
    if value and len(value) <= 64 and value.isprintable():
        return value
    return None


class BodySizeLimitMiddleware:
    """Reject oversized requests before FastAPI parses their JSON body."""

    def __init__(self, app: ASGIApp, max_bytes: int):
        self.application = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            await self.application(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                if int(content_length) > self.max_bytes:
                    await self._reject(scope, send, body_bytes=int(content_length))
                    return
            except ValueError:
                pass

        messages: list[Message] = []
        body = bytearray()
        while True:
            message = await receive()
            messages.append(message)
            if message["type"] == "http.request":
                body.extend(message.get("body", b""))
                if len(body) > self.max_bytes:
                    body_bytes = len(body)
                    body.clear()
                    await self._reject(scope, send, body_bytes=body_bytes)
                    return
                if not message.get("more_body", False):
                    break
            elif message["type"] == "http.disconnect":
                return

        sent = False

        async def replay_receive() -> Message:
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        if scope["path"] not in {"/tick", "/reset"} or scope["method"] != "POST":
            await self.application(scope, replay_receive, send)
            return

        try:
            request_body = json.loads(body)
        except (ValueError, UnicodeDecodeError, RecursionError):
            request_body = "[invalid JSON omitted]"
        ids = request_body if isinstance(request_body, dict) else {}
        token = diagnostics.context.set(
            {
                "request_id": uuid.uuid4().hex,
                "round_id": ids.get("round_id"),
                "tick_id": ids.get("tick_id"),
            }
        )
        started = time.monotonic()
        response_body = bytearray()
        response_status = None

        async def capture_send(message: Message) -> None:
            nonlocal response_status
            if message["type"] == "http.response.start":
                response_status = message["status"]
            elif message["type"] == "http.response.body":
                response_body.extend(message.get("body", b""))
            await send(message)

        diagnostics.raw(
            diagnostics.FROM, diagnostics.TGS,
            {"event": "http.request", "route": scope["path"], "body": request_body},
        )
        try:
            await self.application(scope, replay_receive, capture_send)
        finally:
            try:
                body_json = json.loads(response_body)
            except (ValueError, UnicodeDecodeError, RecursionError):
                body_json = "[non-JSON response omitted]"
            ctx = diagnostics.context.get() or {}
            outcome = ctx.get("outcome", "success" if response_status == 200 else "http_error")
            elapsed_ms = round((time.monotonic() - started) * 1000, 2)
            diagnostics.raw(
                diagnostics.TO, diagnostics.TGS,
                {"event": "http.response", "route": scope["path"],
                 "status": response_status, "outcome": outcome, "body": body_json},
            )
            diagnostics.record(
                diagnostics._status_level(response_status),
                diagnostics.TO, diagnostics.TGS,
                tool_call="http.response", result=outcome,
                status=response_status,
                elapsed_ms=elapsed_ms,
            )
            state = scope.get("state", {})
            payload = state.get("traffic_payload")
            if isinstance(payload, TickRequest):
                traffic_report.report(
                    payload,
                    state.get("traffic_response"),
                    request_id=ctx.get("request_id"),
                    outcome=state.get("traffic_outcome", outcome),
                    status=response_status,
                    elapsed_ms=elapsed_ms,
                    timeout_ms=state.get("traffic_timeout_ms"),
                )
            diagnostics.context.reset(token)

    async def _reject(self, scope: Scope, send: Send, *, body_bytes: int) -> None:
        body = b'{"detail":"request body too large"}'
        trace = scope["method"] == "POST" and scope["path"] in {"/tick", "/reset"}
        context_token = None
        started = time.monotonic()
        if trace:
            context_token = diagnostics.context.set(
                {"request_id": uuid.uuid4().hex, "round_id": None, "tick_id": None}
            )
            diagnostics.raw(
                diagnostics.FROM, diagnostics.TGS,
                {"event": "http.request", "route": scope["path"],
                 "body": "[request body omitted: too large]", "body_bytes": body_bytes},
            )
            diagnostics.record(
                "WARN", diagnostics.FROM, diagnostics.TGS,
                tool_call="http.request", result="payload_too_large", status=413,
            )
        try:
            await send(
                {
                    "type": "http.response.start",
                    "status": 413,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            if trace:
                diagnostics.raw(
                    diagnostics.TO, diagnostics.TGS,
                    {"event": "http.response", "route": scope["path"], "status": 413,
                     "outcome": "payload_too_large",
                     "body": {"detail": "request body too large"},
                     "elapsed_ms": round((time.monotonic() - started) * 1000, 2)},
                )
                diagnostics.record(
                    "WARN", diagnostics.TO, diagnostics.TGS,
                    tool_call="http.response", result="payload_too_large", status=413,
                    elapsed_ms=round((time.monotonic() - started) * 1000, 2),
                )
        finally:
            if context_token is not None:
                diagnostics.context.reset(context_token)


app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_PAYLOAD_BYTES)


async def require_agent_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> None:
    expected = os.getenv("AGENT_TOKEN")
    if not expected or expected == "change-me":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="agent authentication is not configured",
        )
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not secrets.compare_digest(
        credentials.credentials.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


@lru_cache
def create_service() -> AgentService:
    try:
        deadline = duration_from_environment("LLM_DEADLINE_SECONDS", GENERATION_DEADLINE_SECONDS)
        timeout = duration_from_environment("LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)
        if timeout >= deadline:
            raise ProviderConfigurationError(
                "LLM_TIMEOUT_SECONDS must be shorter than LLM_DEADLINE_SECONDS"
            )
        provider = OpenAICompatibleProvider.from_environment(deadline_seconds=deadline)
        if "live" in provider.model.lower():
            # Live model names always use the Gemini Live websocket transport.
            provider = GeminiLiveProvider.from_environment()
        pacer, breaker, tpm_reserve_mode, tpm_billing_ratio = pacing_from_environment()
    except ProviderConfigurationError as exc:
        diagnostics.record(
            "ERROR", diagnostics.LOCAL, diagnostics.AGENT,
            tool_call="agent.boot", message="LLM provider is not configured",
            error_type=type(exc).__name__, error_summary=diagnostics.sanitize(str(exc)),
            log_level=diagnostics.log_level(),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"LLM provider is not configured: {exc}",
        ) from exc
    _log_boot(provider)
    if pacer is not None or breaker is not None:
        diagnostics.record(
            "INFO", diagnostics.LOCAL, diagnostics.AGENT,
            tool_call="agent.pacing", message="quota pacing configured",
            tpm_budget_tokens=pacer.budget_tokens if pacer is not None else 0,
            tpm_window_seconds=pacer.window_seconds if pacer is not None else 0,
            tpm_reserve_mode=tpm_reserve_mode,
            tpm_billing_ratio=tpm_billing_ratio,
            breaker_threshold=breaker.threshold if breaker is not None else 0,
            breaker_base_seconds=breaker.base_seconds if breaker is not None else 0,
            breaker_max_seconds=breaker.max_seconds if breaker is not None else 0,
        )
    return AgentService(
        provider, generation_deadline_seconds=deadline, pacer=pacer, breaker=breaker,
        tpm_reserve_mode=tpm_reserve_mode, tpm_billing_ratio=tpm_billing_ratio,
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/tick", response_model=TickResponse, response_model_exclude_none=True, dependencies=[Depends(require_agent_token)])
async def tick(payload: TickRequest, request: Request) -> TickResponse:
    if traffic_report.enabled():
        request.state.traffic_payload = payload
    service = create_service()
    diagnostics.record(
        "INFO", diagnostics.FROM, diagnostics.TGS,
        tool_call="tick.received", result="accepted",
        event_count=len(payload.events),
        camera_destinations=len(payload.camera.destinations or []),
        camera_destinations_truncated=payload.camera.destinations_truncated,
    )
    for event in payload.events:
        diagnostics.record(
            "DEBUG", diagnostics.FROM, diagnostics.TGS,
            tool_call="tick.event", source=event.type, channel=event.channel,
            speaker=_safe_speaker(event.source),
            # Mirror the rendered no_response marker (#276) so machine broadcasts are
            # independently verifiable in production logs; None omits the field.
            no_response=(
                "true" if is_automated_broadcast(event.job) else None
            ),
        )
    for action_result in payload.action_results:
        diagnostics.record(
            "INFO" if action_result.ok else "WARN",
            diagnostics.FROM, diagnostics.TGS,
            tool_call="action.result",
            result="success" if action_result.ok else "failure",
            response_tick_id=action_result.response_tick_id,
            action_index=action_result.action_index,
            reason=action_result.reason,
        )
    try:
        response = await service.process_tick(payload, request.app.state.sessions)
    except SessionCapacityError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except TickConflictError as exc:
        ctx = diagnostics.context.get()
        if ctx is not None:
            ctx["outcome"] = "conflict"
        diagnostics.record(
            "WARN", diagnostics.FROM, diagnostics.TGS,
            tool_call="tick.result", result="conflict", error_type=type(exc).__name__,
        )
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    ctx = diagnostics.context.get() or {}
    outcome = ctx.get("outcome", "success")
    response_result = ctx.pop("summary_result", None)
    if response_result is None:
        response_result = (
            ("proposed" if response.actions else "quiet") if outcome == "success" else outcome
        )
    diagnostics.record(
        "WARN" if response_result in {"generation_deadline", "provider_timeout", "conflict"}
        else "ERROR" if response_result in {"provider_error", "unknown_error"}
        else "INFO",
        diagnostics.TO, diagnostics.TGS,
        tool_call="tick.response", result=response_result,
        action_count=len(response.actions),
    )
    if traffic_report.enabled():
        request.state.traffic_response = response
        request.state.traffic_outcome = response_result
        if response_result == "generation_deadline":
            request.state.traffic_timeout_ms = round(service.generation_deadline_seconds * 1000)
        elif response_result == "provider_timeout":
            timeout = getattr(service.provider, "timeout_seconds", None)
            if isinstance(timeout, (int, float)):
                request.state.traffic_timeout_ms = round(timeout * 1000)
    return response


@app.post("/reset", response_model=ResetResponse, dependencies=[Depends(require_agent_token)])
async def reset(payload: ResetRequest, request: Request) -> ResetResponse:
    await request.app.state.sessions.reset(payload.round_id)
    diagnostics.record(
        "INFO", diagnostics.FROM, diagnostics.TGS,
        tool_call="reset.result", result="success",
    )
    return ResetResponse()
