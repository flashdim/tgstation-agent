"""Bounded structured digests of evicted round history (issue #238).

Where ``round_summary`` keeps a FIFO of extractive skeleton records, this module
maintains two *structured* views of everything that has scrolled out of raw
retention:

- a **per-area state digest** -- latest observed alerts/power/health for each
  station area plus bounded recent event one-liners;
- a **rolling per-crew digest** -- last-seen tick/area, job, and a few trimmed
  speech lines per speaker ref.

v1 is strictly extractive and deterministic: zero model calls, no network,
byte-identical inputs produce byte-identical output. Digests ride the existing
``older_untrusted_summary`` channel (one JSON array containing a single digest
record); all text is escaped with the same handling as ``round_summary``
records -- player-controlled content is never trusted and never becomes an
instruction.
"""

import html
import json

# Hard caps. The total ceiling matches round_summary.MAX_SUMMARY_BYTES so the
# digest cannot enlarge the untrusted-summary slot it replaces.
MAX_DIGEST_BYTES = 2048
MAX_AREA_LINES = 3
MAX_CREW_LINES = 3
MAX_ENTITIES_PER_AREA = 4
MAX_AREAS = 10
MAX_CREW = 8
LINE_TEXT_BYTES = 160
STALE_TICKS = 40


def empty_digest() -> dict:
    return {"areas": {}, "crew": {}}


def _clean(text: object, limit: int = LINE_TEXT_BYTES) -> str:
    """Same escape discipline as round_summary.observation_record."""
    if not isinstance(text, str):
        return ""
    return html.escape(html.unescape(text)[:limit], quote=True)


def _clean_event_text(text: object) -> str:
    """Escape event text, stripping the service's provenance framing first.

    Stored observations wrap crew events as ``<crew_radio ...>body</crew_radio>``
    (and untrusted events as ``<untrusted_event>...</untrusted_event>``); the
    framing duplicates data the digest already carries structurally, so it is
    dropped before escaping -- same net effect as round_summary.observation_record.
    """
    # Only strip when the text provably starts with one of our known framing
    # tags -- player content that happens to begin with "<" stays intact.
    framings = (
        ("<crew_radio ", "</crew_radio>"),
        ("<crew_speech ", "</crew_speech>"),
        ("<crew_pda ", "</crew_pda>"),
        ("<untrusted_event>", "</untrusted_event>"),
    )
    for opener, closer in framings:
        if isinstance(text, str) and text.startswith(opener):
            body = text.partition(">")[2]
            head, sep, _ = body.rpartition(closer)
            if sep:
                body = head
            text = body
            break
    return _clean(text)


def _trim_lines(entry: dict, key: str, cap: int) -> None:
    lines = entry.get(key) or []
    entry[key] = lines[-cap:]


def update_digest(current: dict | None, observation: dict) -> dict:
    """Fold one evicted observation into the digest (deterministic, in place-safe).

    ``observation`` is the raw user-message payload for a tick. Area attribution
    uses the alert's own ``area`` field when present and otherwise the camera
    area at observation time; crew entries key on speaker_ref (falling back to
    source name only when no ref exists is deliberately NOT done -- refs are
    the stable identity, names change).
    """
    digest = current if isinstance(current, dict) else empty_digest()
    areas = digest.setdefault("areas", {})
    crew = digest.setdefault("crew", {})
    tick = observation.get("tick_id") if isinstance(observation.get("tick_id"), int) else 0
    camera_area = None
    camera = observation.get("camera")
    if isinstance(camera, dict):
        area = camera.get("area")
        if isinstance(area, str) and area:
            camera_area = _clean(area, 128)

    for event in observation.get("events") or []:
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "alert":
            area = event.get("area") if isinstance(event.get("area"), str) else camera_area
            alarm = event.get("alarm_type")
            if not area or not alarm:
                continue
            entry = areas.setdefault(area, {"tick": tick})
            entry["tick"] = tick
            alerts = [a for a in (entry.get("alerts") or []) if a != alarm]
            if event.get("alarm_state") == "triggered":
                alerts.append(alarm)
            entry["alerts"] = alerts[-MAX_AREA_LINES:]
        elif kind in {"radio", "speech", "pda", "system"}:
            area = camera_area or "Station"
            text = _clean_event_text(event.get("text", ""))
            if not text:
                continue
            entry = areas.setdefault(area, {"tick": tick})
            entry["tick"] = tick
            line = {"t": tick}
            channel = event.get("channel")
            if isinstance(channel, str) and channel:
                line["ch"] = _clean(channel, 48)
            line["text"] = text
            entry.setdefault("lines", []).append(line)
            _trim_lines(entry, "lines", MAX_AREA_LINES)
        # Crew lines from comm events with a stable speaker ref.
        ref = event.get("speaker_ref")
        if isinstance(ref, str) and ref and kind in {"radio", "speech", "pda"}:
            text = _clean_event_text(event.get("text", ""))
            entry = crew.setdefault(ref, {"tick": tick})
            entry["tick"] = tick
            if isinstance(event.get("source"), str):
                entry["name"] = _clean(event["source"], 64)
            if isinstance(event.get("job"), str) and event["job"]:
                entry["job"] = _clean(event["job"], 64)
            if camera_area:
                entry["area"] = camera_area
            if text:
                line = {"t": tick, "text": text}
                channel = event.get("channel")
                if isinstance(channel, str) and channel:
                    line["ch"] = _clean(channel, 48)
                elif kind == "pda":
                    line["ch"] = "PDA"
                entry.setdefault("lines", []).append(line)
                _trim_lines(entry, "lines", MAX_CREW_LINES)

    # Snapshot entities: last-seen area (camera at observation time) and states.
    snapshot = observation.get("snapshot")
    if isinstance(snapshot, dict):
        for entity in snapshot.get("entities") or []:
            if not isinstance(entity, dict):
                continue
            ref = entity.get("ref")
            name = entity.get("name")
            state = [s for s in (entity.get("state") or []) if isinstance(s, str)][:4]
            if isinstance(ref, str) and ref and isinstance(name, str):
                entry = crew.setdefault(ref, {"tick": tick})
                entry["tick"] = tick
                entry["name"] = _clean(name, 64)
                job = entity.get("job")
                if isinstance(job, str) and job:
                    entry["job"] = _clean(job, 64)
                if camera_area:
                    entry["area"] = camera_area
                if state:
                    entry["state"] = state
            if camera_area and state:
                area_entry = areas.setdefault(camera_area, {"tick": tick})
                entities = [e for e in (area_entry.get("entities") or [])
                            if not (isinstance(e, dict) and e.get("ref") == ref)]
                entities.append({"name": _clean(name or "?", 64), "state": state})
                area_entry["entities"] = entities[-MAX_ENTITIES_PER_AREA:]

    status = observation.get("status")
    if isinstance(status, dict) and camera_area:
        entry = areas.setdefault(camera_area, {"tick": tick})
        power = status.get("power")
        health = status.get("health")
        if power:
            entry["power"] = _clean(power, 32)
        if isinstance(health, (int, float)):
            entry["health"] = health

    return _expire(digest, tick)


def _expire(digest: dict, now_tick: int) -> dict:
    """Drop entries not refreshed within STALE_TICKS; enforce top-N caps."""
    for key in ("areas", "crew"):
        entries = digest.get(key) or {}
        fresh = {k: v for k, v in entries.items()
                 if now_tick - (v.get("tick") or 0) <= STALE_TICKS}
        # Keep the most recent MAX entries by last-seen tick; dict order breaks
        # ties deterministically (insertion order of first fold).
        ordered = sorted(fresh.items(), key=lambda kv: -(kv[1].get("tick") or 0))
        cap = MAX_AREAS if key == "areas" else MAX_CREW
        digest[key] = dict(ordered[:cap])
    return digest


def _clean_str(value: object, limit: int) -> str | None:
    """Model-output string under the extractive escape discipline; None if not a str."""
    return _clean(value, limit) if isinstance(value, str) else None


def _validate_lines(value: object, cap: int) -> list[dict] | None:
    if value is None:
        return []
    if not isinstance(value, list):
        return None
    lines = []
    for line in value[-cap:]:
        if not isinstance(line, dict):
            return None
        text = _clean_str(line.get("text"), LINE_TEXT_BYTES)
        if not isinstance(line.get("t"), int) or text is None:
            return None
        entry: dict = {"t": line["t"], "text": text}
        channel = _clean_str(line.get("ch"), 48)
        if channel:
            entry["ch"] = channel
        lines.append(entry)
    return lines


def _validate_entity(value: object) -> dict | None:
    if not isinstance(value, dict):
        return None
    name = _clean_str(value.get("name"), 64)
    state = [s for s in (value.get("state") or []) if isinstance(s, str)][:4]
    if name is None:
        return None
    return {"name": name, "state": state}


def validate_model_digest(raw: object) -> dict | None:
    """Strict schema validation for model-generated output (#239); None discards.

    Model output is untrusted like any observation text: every string passes the
    same escaping as extractive records, unknown keys are dropped, caps and entry
    counts are re-enforced, and ANY structural violation discards the whole result
    so callers keep the last valid extractive digest. Accepted shape matches the
    #238 fold output exactly, so the validated digest can replace ``session.digest``
    and later extractive folds continue from it.
    """
    if not isinstance(raw, dict):
        return None
    areas_raw, crew_raw = raw.get("areas"), raw.get("crew")
    if not isinstance(areas_raw, dict) or not isinstance(crew_raw, dict):
        return None
    digest: dict = {"areas": {}, "crew": {}}
    for name, entry in list(areas_raw.items())[-MAX_AREAS:]:
        if not isinstance(name, str) or not name or not isinstance(entry, dict):
            return None
        validated: dict = {"tick": entry.get("tick") if isinstance(entry.get("tick"), int) else 0}
        lines = _validate_lines(entry.get("lines"), MAX_AREA_LINES)
        if lines is None:
            return None
        if lines:
            validated["lines"] = lines
        alerts = entry.get("alerts")
        if alerts is not None:
            if not isinstance(alerts, list) or not all(isinstance(a, str) for a in alerts):
                return None
            cleaned = [_clean(a, 64) for a in alerts[-MAX_AREA_LINES:]]
            if any(cleaned):
                validated["alerts"] = cleaned
        entities = entry.get("entities")
        if entities is not None:
            if not isinstance(entities, list):
                return None
            cleaned_entities = []
            for entity in entities[-MAX_ENTITIES_PER_AREA:]:
                validated_entity = _validate_entity(entity)
                if validated_entity is None:
                    return None
                cleaned_entities.append(validated_entity)
            if cleaned_entities:
                validated["entities"] = cleaned_entities
        power = _clean_str(entry.get("power"), 32)
        if power:
            validated["power"] = power
        health = entry.get("health")
        if isinstance(health, (int, float)) and not isinstance(health, bool):
            validated["health"] = health
        digest["areas"][name] = validated
    for ref, entry in list(crew_raw.items())[-MAX_CREW:]:
        if not isinstance(ref, str) or not ref or not isinstance(entry, dict):
            return None
        validated = {"tick": entry.get("tick") if isinstance(entry.get("tick"), int) else 0}
        lines = _validate_lines(entry.get("lines"), MAX_CREW_LINES)
        if lines is None:
            return None
        if lines:
            validated["lines"] = lines
        for key, limit in (("name", 64), ("job", 64), ("area", 128)):
            value = _clean_str(entry.get(key), limit)
            if value:
                validated[key] = value
        state = entry.get("state")
        if isinstance(state, list):
            cleaned = [s for s in state if isinstance(s, str)][:4]
            if cleaned:
                validated["state"] = cleaned
        digest["crew"][ref] = validated
    return _expire(digest, max(
        (e.get("tick") or 0 for e in [*digest["areas"].values(), *digest["crew"].values()]),
        default=0,
    ))


def render_digest(digest: dict) -> str:
    """Bounded JSON record for the older_untrusted_summary channel.

    Returns a JSON *array* holding one digest record so existing consumers that
    validate ``list[dict]`` (and ``round_summary``'s own record-array parsers)
    keep working. Trims gracefully under MAX_DIGEST_BYTES: line counts shrink,
    then entities drop, then oldest entries -- never truncates mid-string.
    """
    def serialized(value: dict) -> str:
        return json.dumps([{"digest": value}], ensure_ascii=True, separators=(",", ":"))

    for lines_cap in (MAX_AREA_LINES, 2, 1):
        for entities_cap in (MAX_ENTITIES_PER_AREA, 0):
            probe = json.loads(json.dumps(digest))  # deep copy via JSON-safe data
            for entry in probe.get("areas", {}).values():
                entry["lines"] = (entry.get("lines") or [])[-lines_cap:]
                entry["entities"] = (entry.get("entities") or [])[-entities_cap:]
            for entry in probe.get("crew", {}).values():
                entry["lines"] = (entry.get("lines") or [])[-min(lines_cap, MAX_CREW_LINES):]
            text = serialized(probe)
            if len(text.encode("utf-8")) <= MAX_DIGEST_BYTES:
                return text
    # Last resort: newest crew/areas only until it fits.
    probe = empty_digest()
    for key in ("crew", "areas"):
        entries = sorted((digest.get(key) or {}).items(),
                         key=lambda kv: -(kv[1].get("tick") or 0))
        for name, entry in entries:
            candidate = json.loads(json.dumps(probe))
            candidate[key][name] = entry
            text = serialized(candidate)
            if len(text.encode("utf-8")) > MAX_DIGEST_BYTES:
                break
            probe = candidate
    return serialized(probe)
