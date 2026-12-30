"""Measure per-tick LLM context sizes through real service code paths."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "agent"
sys.path.insert(0, str(ROOT))

from app.personality import profile_for_round
from app.protocol import ActionResult, Entity, Event, TickRequest
from app.provider import RequestBudget, _function_tools, _live_function_declarations
from app.service import AgentService

LAWS = [
    {"kind": "zeroth", "text": "++ You may not publish an AI upload. ++"},
    {"kind": "inherent", "number": 1, "text": "Protect the station, crew and guests above all others."},
    {"kind": "inherent", "number": 2, "text": "Asimov: interacting with humans must not harm them; obey orders unless they conflict with higher laws."},
]

AREAS = ["Bridge", "Cargo", "Medical", "Science", "Security", "Engineering",
         "Atmospherics", "Recreation", "Hydroponics", "Arrivals", "Southeast", "South"]

def destinations(n):
    return [{"ref": f"[camera_{i}]", "kind": "camera",
             "name": f"{AREAS[i % len(AREAS)]} {"SE" if i >= 12 else ""}".strip(),
             "area": AREAS[i % len(AREAS)]} for i in range(n)]

def entities(n):
    out = []
    kinds = ["crew", "airlock", "alarm", "apc"]
    for i in range(n):
        k = kinds[i % 4]
        e = {"ref": f"[mob_{i}]" if k == "crew" else f"[{k}_{i}]", "kind": k,
             "name": f"Crew Member {i}" if k == "crew" else f"{k.title()} {i}",
             "x": 10 + i * 3 % 200, "y": 5 + i * 7 % 150, "state": ["open"] if k == "airlock" else []}
        if k == "crew":
            e["job"] = ["Atmospheric Technician", "Medical Doctor", "Captain", "Bar"][i % 4]
            e["health"] = 100.0; e["life_status"] = "stable"; e["sensors_on"] = True
        out.append(e)
    return [Entity.model_validate(e) for e in out[:n]]

def events(n):
    out = []
    texts = ["anyone see the captain, his PDA pinged twice", "atmos leak near south east maintenance",
             "we need medical up here, patient critical", "power distribution back online in crew quarters",
             "who took my toolbox from engineering again", "reminder: drill in thirty minutes on common"]
    for i in range(n):
        t = i % 6
        if t == 0:
            e = {"type": "radio", "time": 1000.0 + i, "source": f"Crew Member {i}",
                 "job": "Atmospheric Technician", "channel": "Engineering",
                 "text": texts[i % len(texts)], "event_id": f"evt-{i}"}
        elif t == 1:
            e = {"type": "speech", "time": 1000.0 + i, "source": f"Crew Member {i}",
                 "job": "Medical Doctor", "text": texts[(i + 2) % len(texts)],
                 "speaker_ref": f"[mob_{i}]"}
        elif t == 2:
            e = {"type": "pda", "time": 1000.0 + i, "source": f"Crew Member {i}",
                 "job": "Captain", "ref": f"[crew_{i}]", "text": texts[(i + 3) % len(texts)]}
        elif t == 3:
            e = {"type": "alert", "time": 1000.0 + i, "alarm_state": "triggered",
                 "alarm_type": "Fire", "area": AREAS[i % len(AREAS)], "text": ""}
        elif t == 4:
            e = {"type": "law_change", "time": 1000.0 + i, "text": "laws updated by research staff"}
        else:
            e = {"type": "system", "time": 1000.0 + i, "text": "shuttle docked at this station"}
        out.append(Event.model_validate(e))
    return out[:n]

def action_results(n):
    out = []
    for i in range(n):
        d = {"action_index": i, "type": ["say_radio", "examine", "take_picture"][i % 3],
             "ok": True, "response_tick_id": max(1, i)}
        if d["type"] == "examine":
            d["examine_text"] = "You see a crew member standing next to a locker. " * 25
        elif d["type"] == "take_picture":
            d["photo_summary"] = "A dim corridor with flickering lights and scattered debris. " * 22
        out.append(ActionResult.model_validate(d))
    return out

def make_tick(number, profile="typical"):
    cfg = {
        "quiet":   {"nent": 8,  "ndest": 12, "nev": 0,  "nres": 0, "nphoto": 0},
        "typical": {"nent": 24, "ndest": 16, "nev": 3,  "nres": 1, "nphoto": 4},
        "heavy":   {"nent": 60, "ndest": 48, "nev": 50, "nres": 3, "nphoto": 32},
    }[profile]
    return TickRequest.model_validate({
        "version": 1, "tick_id": number, "round_id": "r1", "station_name": "DM Entropy",
        "laws": LAWS,
        "status": {"name": "AI 3000", "health": 100, "max_health": 100, "power": "normal"},
        "camera": {"area": AREAS[0], "camera_ref": "[camera_0]", "x": 42, "y": 71, "z": 1,
                   "destinations": destinations(cfg["ndest"]), "destinations_truncated": False},
        "photos": ([{"ref": f"[photo_{i}]", "name": f"Stored photo {i}"} for i in range(cfg["nphoto"])]
                   or None),
        "events": events(cfg["nev"]),
        "action_results": action_results(cfg["nres"]),
        "snapshot": {"entities": [e.model_dump(mode="json") for e in entities(cfg["nent"])],
                     "truncated": False},
        "station": {"shuttle": None, "alert_level": "green", "emergency_access": None},
    })

def b(s):  # bytes of a json-serialisable string or object
    if not isinstance(s, str):
        s = json.dumps(s, ensure_ascii=False, separators=(",", ":"))
    return len(s.encode("utf-8"))

service = AgentService(provider=None, personality_seed=b"seed")
personality = profile_for_round(b"seed", "r1")

def user_message(payload):
    # Mirror service.process_tick's call: communications from ledger summary (empty),
    # destinations maintained on session (use payload's full list).
    return service._user_message(
        payload, [], None,
        camera_destinations=payload.camera.destinations,
        camera_destinations_truncated=False,
        pending_action_results=None, action_communication_sources=None,
        photo_first_seen_ticks={},
    )

def system_message(payload):
    has_pda = any(e.type == "pda" for e in payload.events)
    return service._system_message(payload, personality)

TOOLS_OPENAI = _function_tools()
TOOLS_LIVE = _live_function_declarations()
BUDGET = RequestBudget(131072, 1024)   # cloud default; units ~ bytes of serialized request

print("=" * 78)
print("COMPONENT SIZES (bytes)")
print("=" * 78)
rows = []
for profile in ("quiet", "typical", "heavy"):
    p = make_tick(5, profile)
    sysm, userm = system_message(p), user_message(p)
    obs = json.loads(userm)
    sections = {k: b(v) for k, v in obs.items() if v not in (None, [], {}, "")}
    top = sorted(sections.items(), key=lambda kv: -kv[1])[:6]
    rows.append((profile, len(sysm.encode()), len(userm.encode())))
    print(f"\n[{profile}] system={len(sysm.encode())} B  user_observation={len(userm.encode())} B")
    print("  observation sections (top):", ", ".join(f"{k}={v}" for k, v in top))

tool_openai = b(json.dumps(TOOLS_OPENAI, ensure_ascii=True, separators=(",", ":")))
tool_live = b(json.dumps({"tools": [{"function_declarations": TOOLS_LIVE}]}, ensure_ascii=False))
print(f"\ntool schema (openai wire): {tool_openai} B for {len(TOOLS_OPENAI)} tools")
print(f"tool declarations (live) : {tool_live - b('{\"tools\":[]}')} B payload")

print()
print("=" * 78)
print("FULL REQUEST ESTIMATE PER TICK vs CONTEXT BUDGETS (units ~ bytes)")
print("=" * 78)
# estimate = len(json.dumps(request)) + 1024 + 64*message_count, per RequestBudget.estimate
def estimate(messages, tools):
    req = {"model": "m", "messages": messages, "tools": tools}
    return BUDGET.estimate(req, len(messages))

hist_profiles = ["quiet", "typical", "heavy"]
for budget in (131072, 65536, 32768, 16384):
    BUDGET.context_tokens = budget
    line = [f"budget {budget:>7}:"]
    msgs = []
    for turn in range(1, 15):
        profile = hist_profiles[(turn - 1) % 3]
        p = make_tick(turn, profile)
        msgs.append({"role": "user", "content": user_message(p)})
        msgs.append({"role": "assistant", "content": '[{"type":"say_radio","channel":"Common","message":"copy"}]'})
        est = estimate([{"role": "system", "content": system_message(make_tick(turn, profile))}, *msgs], TOOLS_OPENAI)
        if turn in (1, 2, 4, 6, 8, 10, 12, 14):
            line.append(f"t{turn}={est // 1024}K")
    print(" ".join(line))
BUDGET.context_tokens = 131072

import os
KEEP = max(int(os.getenv("LLM_COMPACT_KEEP_TURNS", "4")), 0) or 2
print()
print("=" * 78)
print(f"HISTORY COMPACTION PROTOTYPE (keep latest K={KEEP} raw user turns)")
print("=" * 78)

def compact(content):
    """Replace an old observation with a digest: drop snapshot/camera/photos,
    keep events + action results trimmed. Mirrors what service could store."""
    try:
        obs = json.loads(content)
    except ValueError:
        return content
    if "snapshot" not in obs and "camera" not in obs:
        return content  # already compacted or tiny
    digest = {"tick_id": obs.get("tick_id"), "compacted": True}
    evs = []
    for e in obs.get("events", [])[:20]:
        ev = {k: e[k] for k in ("type", "source", "channel", "text") if k in e}
        evs.append(ev)
    digest["events"] = evs
    res = []
    for r in obs.get("action_results", [])[:10]:
        res.append({k: r[k] for k in ("type", "ok", "reason") if k in r})
    digest["action_results"] = res
    return json.dumps(digest, ensure_ascii=False, separators=(",", ":"))

for budget in (131072, 32768):
    BUDGET.context_tokens = budget
    msgs, cmsgs = [], []
    out = [f"budget {budget:>7}:"]
    for turn in range(1, 25):
        profile = hist_profiles[(turn - 1) % 3]
        p = make_tick(turn, profile)
        um = user_message(p)
        msgs.append({"role": "user", "content": um})
        # Latest-K raw retention, matching service._compaction_keep semantics.
        cmsgs.append({"role": "user", "content": um if turn > 24 - KEEP else compact(um)})
        # drop assistant pairing offsets: keep both lists aligned turn-by-turn
        a = {"role": "assistant", "content": '[{"type":"say_radio","channel":"Common","message":"copy"}]'}
        msgs.append(dict(a)); cmsgs.append(dict(a))
        sysm = system_message(make_tick(turn, profile))
        raw = estimate([{"role": "system", "content": sysm}, *msgs[-8:]], TOOLS_OPENAI)   # windowed like service eviction
        comp = estimate([{"role": "system", "content": sysm}, *cmsgs[-8:]], TOOLS_OPENAI)
        if turn in (4, 8, 16, 24):
            out.append(f"t{turn}: raw={raw // 1024}K compacted={comp // 1024}K ({100 * comp // max(raw, 1)}%)")
    print(" ".join(out))
BUDGET.context_tokens = 131072

print()
print("=" * 78)
print(f"STRUCTURED DIGEST (#238) - FLATTENED CURVE over 40 turns, keep latest K={KEEP} raw")
print("=" * 78)
import html
from app.digest import empty_digest, render_digest, update_digest

TURNS = 40
turn_obs = []
for turn in range(1, TURNS + 1):
    profile = hist_profiles[(turn - 1) % 3]
    p = make_tick(turn, profile)
    turn_obs.append((p, user_message(p)))

# The service retains a bounded raw window (keep*2 messages) and injects the
# digest into the latest request only, so per-turn prompt size oscillates with
# the quiet/typical/heavy tick cycle. The #243-style saturation to watch for is
# the *retained-history contribution* growing without bound; here that shows up
# as the digest's marginal bytes over a no-compaction baseline. Flattened =
# those marginal bytes stay bounded (<= digest cap + escape overhead) at every
# sampled turn, regardless of round length.
for budget in (131072, 32768):
    BUDGET.context_tokens = budget
    digest = empty_digest()
    folded = 0
    msgs, raw_msgs = [], []
    out = [f"budget {budget:>7}:"]
    deltas = []
    for turn, (p, um) in enumerate(turn_obs, start=1):
        # Oldest turns past the retained window fold into the digest exactly
        # like service._fold_digest does (from stored wire content, framing included).
        while folded < turn - KEEP:
            digest = update_digest(digest, json.loads(turn_obs[folded][1]))
            folded += 1
        if folded:
            obs = json.loads(um)
            obs["older_untrusted_summary"] = html.escape(render_digest(digest), quote=True)
            um = json.dumps(obs, ensure_ascii=False, separators=(",", ":"))
        msgs.append({"role": "user", "content": um})
        raw_msgs.append({"role": "user", "content": turn_obs[turn - 1][1]})
        a = {"role": "assistant", "content": '[{"type":"say_radio","channel":"Common","message":"copy"}]'}
        msgs.append(dict(a)); raw_msgs.append(dict(a))
        sysm = system_message(make_tick(turn, profile))
        head = [{"role": "system", "content": sysm}]
        dig_est = estimate([*head, *msgs[-8:]], TOOLS_OPENAI)
        raw_est = estimate([*head, *raw_msgs[-8:]], TOOLS_OPENAI)
        if turn in (4, 8, 16, 24, 32, 40):
            delta_kb = (dig_est - raw_est) // 1024
            deltas.append(dig_est - raw_est)
            out.append(f"t{turn}={dig_est // 1024}K(+{delta_kb}K)")
    # Escaped digest overhead (html.escape inflates the ~2KB cap with &quot;
    # sequences); flattened = it rises to a plateau and stays there, no growth
    # with round length. Pre-warmup samples (nothing folded yet) excluded.
    active = [d for d in deltas if d > 0]
    tail = active[-3:]  # saturated plateau; the first sample is the fill ramp
    flat = (len(tail) == 3 and max(tail) - min(tail) <= 256
            and max(active) <= 12 * 1024)
    print(" ".join(out), "| bounded overhead, flattened" if flat else "| NOT FLAT")
print(f"digest bytes at t{TURNS}: {b(render_digest(digest))} B (cap 2048)")
BUDGET.context_tokens = 131072

print()
print("=" * 78)
print("SECTION-BREAKDOWN FOR TYPICAL HEAVY TICK (what compaction drops)")
print("=" * 78)
p = make_tick(5, "heavy")
obs = json.loads(user_message(p))
for k in sorted(obs, key=lambda k: -b(obs[k])):
    if obs[k] in (None, [], {}, ""):
        continue
    print(f"  {k:>34}: {b(obs[k]):>7} B")
