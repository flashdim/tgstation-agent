"""Opt-in, bounded reports of validated tick traffic."""

import html
import json
import os
from datetime import UTC, datetime

from app import diagnostics
from app.protocol import AiAnnouncement, PdaMessage, SayRadio, TickRequest, TickResponse

MAX_REPORT_CHARS = 16384
MAX_FIELD_CHARS = 600


def enabled() -> bool:
    return os.getenv("LLM_TRAFFIC_REPORT", "off").strip().lower() in {"on", "true", "1"}


def _encoded(value: object) -> str:
    if isinstance(value, str):
        for _ in range(diagnostics.MAX_DEPTH):
            decoded = html.unescape(value)
            if decoded == value:
                break
            value = decoded
        else:
            value = "[nested encoding omitted]"
    safe = diagnostics.sanitize(value)
    if isinstance(safe, str) and len(safe) > MAX_FIELD_CHARS:
        safe = safe[:MAX_FIELD_CHARS] + "[truncated]"
    return json.dumps(safe, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def _fields(**values: object) -> str:
    return " ".join(f"{key}={_encoded(value)}" for key, value in values.items() if value is not None)


def report(
    payload: TickRequest,
    response: TickResponse | None,
    *,
    request_id: str | None,
    outcome: str,
    status: int | None,
    elapsed_ms: float,
    timeout_ms: float | None = None,
) -> None:
    """Write a single report without claiming causal attribution or game delivery."""
    events = payload.events
    actions = response.actions if response is not None else []
    results = payload.action_results
    timestamp = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    header = (
        f"{timestamp} INFO traffic.report "
        + _fields(
            request_id=request_id,
            round_id=payload.round_id,
            tick_id=payload.tick_id,
            result=outcome,
            http_status=status,
            agent_processing_ms=elapsed_ms,
            timeout_ms=timeout_ms,
            inputs=len(events),
            actions=len(actions),
            prior_results=len(results),
        )
    )
    input_rows = []
    for index, event in enumerate(events):
        input_rows.append(
            "input[" + str(index) + "]{" + _fields(
                type=event.type,
                event_id=event.event_id,
                source=event.source,
                channel=event.channel,
                text=event.text,
            ) + "}"
        )
    action_rows = []
    for index, action in enumerate(actions):
        fields: dict[str, object] = {"type": action.type}
        if isinstance(action, (SayRadio, AiAnnouncement, PdaMessage)):
            fields["message"] = action.message
        if isinstance(action, SayRadio):
            fields["channel"] = action.channel
        if isinstance(action, PdaMessage):
            fields["target_ref"] = action.target_ref
        action_rows.append(f"proposed[{index}]" + "{" + _fields(**fields) + "}")
    result_rows = []
    for index, result in enumerate(results):
        result_rows.append(
            "prior_result[" + str(index) + "]{" + _fields(
                response_tick_id=result.response_tick_id,
                action_index=result.action_index,
                type=result.type,
                ok=result.ok,
                reason=result.reason,
            ) + "}"
        )

    # Reserve room for an explicit omission marker instead of cutting a field mid-escape.
    remaining = MAX_REPORT_CHARS - len(header) - 48
    selected_actions, selected_inputs, selected_results = [], [], []
    for rows, selected in (
        (action_rows, selected_actions), (input_rows, selected_inputs), (result_rows, selected_results)
    ):
        for row in rows:
            if len(row) + 1 > remaining:
                break
            selected.append(row)
            remaining -= len(row) + 1
    selected = selected_inputs + selected_actions + selected_results
    omitted = len(input_rows) + len(action_rows) + len(result_rows) - len(selected)
    suffix = f" omitted_entries={omitted}" if omitted else ""
    print(header + "".join(" " + row for row in selected) + suffix, flush=True)
