"""Bounded extractive summaries of older, untrusted observations."""

import asyncio
import html
import json

MAX_SUMMARY_BYTES = 2048
MAX_INPUT_BYTES = 16384


async def merge_summary(previous: str, observations: list[str]) -> str:
    await asyncio.sleep(0)
    records = json.loads(previous) if previous else []
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError("invalid previous summary")
    for observation in observations:
        data = json.loads(observation)
        camera, status = data["camera"], data["status"]
        record = {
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
        records.append(record)
    while records:
        result = json.dumps(records, ensure_ascii=True, separators=(",", ":"))
        if len(result.encode("utf-8")) <= MAX_SUMMARY_BYTES:
            return result
        records.pop(0)
    return ""
