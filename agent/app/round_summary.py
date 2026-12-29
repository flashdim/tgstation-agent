"""Bounded extractive summaries of older, untrusted observations."""

import asyncio
import html
import json

MAX_SUMMARY_BYTES = 2048
MAX_INPUT_BYTES = 16384


def _records_from(previous: str) -> list[dict]:
    records = json.loads(previous) if previous else []
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError("invalid previous summary")
    return records


def _merge_bounded(records: list[dict]) -> str:
    while records:
        result = json.dumps(records, ensure_ascii=True, separators=(",", ":"))
        if len(result.encode("utf-8")) <= MAX_SUMMARY_BYTES:
            return result
        records.pop(0)
    return ""


def observation_record(data: dict) -> dict:
    """Bounded escaped skeleton of one user observation; shared by both summarizers."""
    camera, status = data["camera"], data["status"]
    return {
        "tick": data["tick_id"],
        "area": html.escape(html.unescape(camera["area"])[:128], quote=True),
        "power": status["power"],
        "health": status["health"],
        "events": [
            {
                "type": event["type"],
                "text": html.escape(
                    html.unescape(
                        event.get("text", "")
                        .partition(">")[2]
                        .rpartition("</untrusted_event>")[0]
                    )[:256],
                    quote=True,
                ),
            }
            for event in data["events"]
            if event["type"] in {"alert", "system"}
        ][:4],
    }


def compact_action(action: dict) -> dict:
    """One proposed action reduced to what stays useful once it is no longer raw."""
    record = {"type": str(action.get("type", "?"))[:32]}
    for key, limit in (("channel", 48), ("message", 160)):
        value = action.get(key)
        if isinstance(value, str) and value:
            record[key] = html.escape(html.unescape(value)[:limit], quote=True)
    refs = [
        str(value)[:48]
        for key, value in action.items()
        if key.endswith("_ref") and isinstance(value, (str, int))
    ]
    if refs:
        record["refs"] = refs[:4]
    return record


def compact_results(results: object) -> list[dict]:
    """Outcome flags for the results a tick reported, bounded and type-only."""
    if not isinstance(results, list):
        return []
    return [
        {"type": str(result.get("type", "?"))[:32], "ok": bool(result.get("ok"))}
        for result in results
        if isinstance(result, dict)
    ][:8]


def append_records(previous: str, records: list[dict]) -> str:
    """Chronologically merge new bounded records into the summary array."""
    return _merge_bounded([*_records_from(previous), *records])


async def merge_summary(previous: str, observations: list[str]) -> str:
    await asyncio.sleep(0)
    records = _records_from(previous)
    for observation in observations:
        records.append(observation_record(json.loads(observation)))
    return _merge_bounded(records)
