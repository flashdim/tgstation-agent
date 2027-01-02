# DM <-> agent protocol v1

Source of truth: `agent/app/protocol.py` (Pydantic). JSON Schemas are generated into `docs/schema/`
with `cd agent && python -m app.export_schema`; CI fails if they are stale. Any shape change must update
this file, the schemas, and the matching DM issues.

## Transport

- DM is the only initiator (`rustg_http_request_async`). The agent never connects to the game server.
- Every request carries `Authorization: Bearer <AGENT_TOKEN>` and `Content-Type: application/json`.
  Missing or wrong token: `401`. If the agent's `AGENT_TOKEN` is missing or left as `change-me`,
  authenticated requests return `503` because authentication is not configured. The token is never
  logged.
- One request in flight at a time (DM lock). The response is the result of that single request; DM polls
  it with `rustg_http_check_request`. No server push or WebSocket is used between DM and the agent.
  The agent may independently use an outbound WebSocket for Gemini Live inference.

| Endpoint | Request | Response |
|---|---|---|
| `POST /tick` | `TickRequest` | `TickResponse` |
| `POST /reset` | `ResetRequest` | `{"ok": true}` |
| `GET /health` | none | `{"status": "ok"}` (no auth) |

## Tick replay behavior

- Within one agent process, requests are identified by `(round_id, tick_id)`. Missing or null
  `round_id` uses the shared default round; an empty string is a separate round. Invalid request
  fields, including a nonpositive `tick_id`, are rejected with `422` before processing.
- The agent fingerprints the complete validated request, including defaults, with SHA-256 over
  canonical JSON. Equivalent JSON key order or omitted defaults does not change the fingerprint.
  The replay cache stores only the fingerprint and response, not player text in a cache key.
- A matching completed request returns its original `200` response without generating again or
  appending to conversation history. Matching concurrent requests share one generation and result;
  a conflicting payload for a retained or in-flight ID gets `409`. A successful cached response
  remains replayable even after newer ticks. A tick at or below the highest successfully processed
  ID that is not retained as a success gets `409` (stale or evicted), rather than generating again.
  Higher IDs are processed normally, even if they contain similar events.
- Each round retains at most 64 tick IDs, ordered by most recent completed attempt, including
  failed attempts; replay cache hits do not extend retention. The oldest entry is evicted first.
  Failed entries retain only their fingerprint, to reject conflicting reuse while retained. If a
  failed entry is evicted before a higher tick succeeds, its ID can be attempted again with any
  payload. The highest-successful-ID watermark remains until reset. Round state is isolated;
  `/reset` invalidates that round before cancelling queued/active generation, discarding late
  results, and closing its provider session. Old queued work cannot attach to a replacement round.
  An omitted or null reset round clears all rounds; a new round ID starts a fresh state.
  Reset-invalidated waiters return empty actions. There are at most 64 round states per process;
  starting another returns `503` until unused rounds are reset.
- A provider error or generation deadline still returns `200` with empty actions, as before, but
  is not cached as a successful response and is not appended to history. A context-budget error
  behaves the same way. Concurrent waiters share that result; a later identical retry can invoke
  generation again unless it has become stale.
  The result is indistinguishable on the wire from a successful empty action list. One generation
  may itself make several provider attempts inside the same deadline: bounded retries of transient
  failures (connection errors, HTTP 5xx), and one fallback attempt after an explicit 429 or, when
  enabled, after exhausted transient retries. Cancelling an
  HTTP waiter does not cancel the shared generation; it continues until completion or deadline.
  If generation itself is cancelled or the process exits, no successful result is recorded and
  a later retry can generate again. Unexpected errors may produce `500` and are not cached.
- This is not exactly-once game execution: receiving the same cached actions twice does not prevent
  DM from dispatching them twice, and an ambiguous acknowledgment does not establish whether an
  action ran. Senders must handle unknown outcomes conservatively rather than blindly redispatch.
  State is in memory only, is not shared across agent processes, and is lost on restart. The
  current TG sender restores events after failures and sends them under a **new** tick ID, so an
  ambiguous HTTP retry is not an idempotent replay. `event_id` can correlate known utterance fanout
  and retries, and `response_tick_id` can correlate later action results, but neither tells DM whether
  an action from an ambiguous response was executed. Senders must handle that unknown outcome
  conservatively.

## Versioning

- `version` is an integer, currently `1`. Both directions carry it.
- Additive, optional fields do not bump the version. Anything else (rename, removal, new required field,
  changed meaning) bumps it. The agent rejects unknown versions with `422`; DM treats a non-2xx or
  unparsable response as "no actions".
- Models use `extra="forbid"`, so unknown fields are rejected rather than ignored. Deploy receiving
  support before a sender emits a new optional field.
- `pda` is an additive event variant in v1. Deploy an agent that accepts it before enabling the TG
  sender. An older agent rejects a tick containing this unknown event type with `422`; disable sending
  it before rolling the agent back. Existing senders that do not emit it remain compatible.
- `ActionResult.reason` is a closed set. The additive `invalid_channel` and `network_unavailable`
  values retain protocol version 1 because they add accepted values without changing existing
  meanings or request shape. The current TG sender emits these values, so deploy a receiver that
  accepts them before enabling that sender. An older agent rejects either unknown value with `422`;
  stop emitting them before rolling the agent back. Older senders can continue using the existing
  reason codes.
- Speech `event_id` and `action_results[].response_tick_id` are optional request fields. Deploy the
  agent receiver first. The current TG sender emits both fields; older senders can omit them. Before
  rolling the agent back, stop the TG sender from emitting them.
- `state_laws` is an additive v1 action. Deploy TG dispatcher support before the agent emits it;
  older dispatchers drop it as `unknown_type`. Roll back the agent before removing TG support.
- `crew_manifest` is an additive v1 action; successful `action_results` may include the additive
  `crew_manifest` result object. Deploy TG support for both before the agent emits the action or
  sends its result. Older agents reject the result field with `422`; stop returning it and stop
  dispatching the action before rolling the agent back. Existing clients can omit the result field.
- `crew_monitor` is an additive v1 action; successful `action_results` may include the additive
  `crew_monitor` result object. Deploy an agent that accepts both before TG emits either. Older
  agents reject the result field with `422`; stop returning it before rolling back. Existing senders
  can omit the result field, and older dispatchers drop the new action as `unknown_type`.
- `alert_list` is an additive v1 action; successful `action_results` may include the additive
  `alert_list` result object. Deploy an agent that accepts both before TG dispatches the action or
  sends its result. Older agents reject the result field with `422`; stop returning it and stop
  dispatching the action before rolling the agent back. Structured alarm fields on `alert` events
  are also additive; stop sending those events before rolling back to an older agent.
- `toggle_camera_light` is an additive v1 action with no arguments. Deploy TG dispatcher support
  before the agent emits it; older dispatchers drop it as `unknown_type`. Roll back the agent before
  removing TG support.
- `toggle_sensors` is an additive v1 action with no arguments. Deploy TG dispatcher support
  (flashdim/tgstation#168) before the agent emits it; older dispatchers drop it as `unknown_type`.
  Roll back the agent before removing TG support.
- `examine` is an additive v1 action, and `action_results[].examine_text` is an additive optional
  result field. Deploy TG support for the action and result before the agent emits `examine`; older
  agents reject ticks containing `examine_text`, so stop sending it before rolling the agent back.
  Existing clients can omit the result field.
- `take_picture` is an additive v1 action, and `action_results[].photo_summary` is an additive
  optional result field. Deploy TG support for the action and result before the agent emits
  `take_picture`; older agents reject ticks containing `photo_summary`, so stop sending it before
  rolling the agent back. Existing clients can omit the result field.
- `photos` (request) and `pda_message.photo_ref` (response) are additive optional v1 fields for
  attaching a stored silicon-camera photo to an outgoing PDA message. Deploy TG support before the
  agent sends `photo_ref`; older TG dispatchers reject it as invalid action arguments. Older agents
  reject ticks containing `photos`, so stop sending it before rolling the agent back.
- `call_emergency_shuttle`, `set_security_level`, `toggle_emergency_access`,
  `set_status_message` and `set_status_picture` are additive v1 actions, the `station`
  feedback object is an additive optional request field, `communications` is an additive
  `snapshot.entities[].kind` value, and `not_available` is an additive `action_results[]`
  reason. Deploy TG dispatcher support before the agent emits these actions; older dispatchers
  drop them as `unknown_type`. Older agents reject ticks containing `station`, so stop sending it
  before rolling the agent back. Existing senders can omit `station`; existing clients can omit
  the new snapshot kind.
- `read_security_records` and `read_medical_records` are additive v1 actions, the
  `security_records` and `medical_records` result objects are additive optional
  `action_results[]` fields, and `records_console` is an additive `snapshot.entities[].kind`
  value. Deploy TG dispatcher support before the agent emits these actions; older dispatchers
  drop them as `unknown_type`. Older agents reject ticks containing `records_console` entities
  or the new result fields, so stop sending them before rolling the agent back. Existing
  clients can omit the new snapshot kind and result fields.
- `toggle_door_emergency_access` and `hack_airlock_control` are additive v1 actions, and the
  `welded`, `emergency_access`, `no_power`, `ai_control_disabled`, `ai_control_hacked` and
  `hacking_in_progress` tags are additive values of the free-form `snapshot.entities[].state`
  list. Deploy an agent that accepts them before a TG build emits them: older dispatchers drop the
  new action types as `unknown_type`, and existing clients tolerate unknown state tags because the
  field is an open string list. Rolling back is symmetric -- stop emitting both, then stop sending
  the new tags.
- The record write actions (`set_wanted_status`, `set_security_note`, `add_medical_note`) are
  additive v1 actions gated on the same `records_console` entity kind, and each records row may
  carry an additional optional `record_ref` string used to target writes. Deploy agents that
  accept the optional `record_ref` field before a TG build starts emitting it (older agents
  reject unknown fields), and deploy TG dispatcher support before the agent emits write actions
  (older dispatchers drop them as `unknown_type`). Rolling back is symmetric: stop emitting
  writes and record refs before reverting the agent.
- `trigger_fire_alarm`, `reset_fire_alarm` and `set_fire_alarm_auto_detect` are additive v1
  actions, `fire_alarm` is an additive `snapshot.entities[].kind` value, and the fire alarm state
  tags `no_power` and `auto_detect_off` are additive values of the open
  `snapshot.entities[].state` list. Deploy agents that accept all three before a TG build dispatches
  or emits them: older dispatchers drop the new action types as `unknown_type`, and existing clients
  tolerate unknown state tags because the field is an open string list, but they reject ticks
  containing entities of an unknown kind with `422`. Stop serializing fire alarms under the new
  kind (emit the legacy generic `alarm` entities) before rolling the agent back. Rolling forward is
  gated the same way as every additive action: TG wire changes land only after this contract ships.
- `TickResponse.error` is an additive optional **response** field carrying a closed set of degraded
  generation kinds (`context_budget_exceeded`, `generation_deadline`, `provider_timeout`,
  `provider_error`). It appears only when the agent accepted the tick but could not generate, and is
  omitted on every successful response (including deliberate quiet ticks), so healthy responses are
  unchanged. It is observability-only: DM dispatch, retry, and lock behavior must not depend on it.
  Older DM ignores the unknown key, and a newer DM talking to an older agent simply never sees it, so
  no special deploy ordering is required beyond ordinary rolling upgrades.
- `toggle_floor_bolts`, `set_auto_announce_channel`, `set_core_display` and `set_ai_status_display`
  are additive v1 actions (agent #29/#46), and the optional request status echoes `floor_bolts`,
  `auto_announce_channel`, `radio_frequency` and `core_display` are additive optional fields. Deploy
  TG dispatcher support (flashdim/tgstation#77) before the agent emits these actions; older
  dispatchers drop them as `unknown_type`. Newer DM sends the status echoes to agents that reject
  unknown request keys, so stop sending them before rolling the agent back; existing senders can
  omit all four.
- `radio_channels` (#252) is additive optional like those echoes but in the other direction: TG's
  serializer support should deploy before the DM starts sending it, because an older agent rejects
  unknown request keys with `422`. Senders may omit it; the agent then keeps its pre-#252 behavior
  and TG remains the sole referee for channel names.
- `hangup_holopad`, `project_on_holopad`, `project_off_holopad` and `speak_via_holopad` are additive
  v1 actions, `holopad` is an additive `snapshot.entities[].kind` value, and `holopad_call` is an
  additive event variant. Deploy TG dispatcher support (flashdim/tgstation#76) before the agent
  emits these actions; older dispatchers drop them as `unknown_type`. Deploy agents that accept
  the new event before TG starts sending it; older agents reject ticks containing it with `422`.
  Stop emitting the event before rolling back to an older agent. Existing senders can omit the
  event and the new snapshot kind; existing clients tolerate unknown kinds because they are already
  open strings in their parsers.
- TG raises `holopad_call` for any queued incoming call regardless of the agent's current camera
  view (a #76 follow-up), and its `text` names the pad's area ("Incoming call from X at AREA.") so
  agents can navigate to a ringing pad they cannot see yet. Content-only change: the event shape is
  unchanged, older agents keep accepting it, and TG may keep emitting it to them.
- `holopad_presence_request` is an additive event variant like `holopad_call`, raised when a
  crew member presses "Request AI's Presence" on a holopad. It carries the requesting crew
  member as `source`/`job`, the pad's ref, and the pad's area name in `text`; the agent is free
  to ignore it (it is a request, not an obligation). Same rollout rule as `holopad_call`:
  deploy agents that accept the event before TG starts sending it; older agents reject ticks
  containing it with `422`. Stop emitting the event before rolling back to an older agent.
- `call_holopad` shipped in the initial #76 wave and was removed before broad adoption: TG-side it
  was an alias for `project_on_holopad` (both call `attack_ai_secondary`) that never dialed —
  placing a queued holocall requires a living caller standing on the pad, which the AI can never
  be — and re-emitting it toggled the projection back off. Agents no longer emit the action; TG
  drops its handler in the same rollout that adds `speak_via_holopad`. Older dispatchers may keep
  accepting it harmlessly.

## Limits

| Limit | Value | Enforced by |
|---|---|---|
| Request body | 64 KiB | agent (`413`), DM must cap before sending |
| `events` per tick | 50 (oldest dropped, count in `dropped_events`) | DM buffer |
| `radio_channels` vocabulary (#252) | 32 entries max; each name 1–64 Unicode code points, empty string rejected (`422`) | agent |
| `snapshot.entities` | 60 (`truncated: true` if cut) | DM |
| `photos` per tick | 32 (most recent kept; refs unique) | DM caps; agent rejects more (`422`) |
| `camera.destinations` and `camera.destinations_delta` | bounded by the 64 KiB request body | agent; DM must cap before sending |
| `laws[].text`, `events[].text`, action `message` fields | 500 chars each | both |
| `station_name` | 80 Unicode code points | DM truncates; agent rejects longer values (`422`) |
| `personality_presets` | 16 presets; preset IDs 1–32 ASCII letters, digits, `_` or `-` (first char alphanumeric); style traits use closed enums | agent |
| Speech event ID | 1-64 ASCII letters, digits, `_` or `-` | agent |
| Action result response tick ID | positive integer when present | agent |
| `action_results[].examine_text` | 2,000 Unicode code points | DM truncates; agent rejects longer values (`422`) |
| `action_results[].photo_summary` | 2,000 Unicode code points | DM truncates; agent rejects longer values (`422`) |
| `action_results[].crew_manifest` | bounded by the 64 KiB request body | DM must cap before sending; agent validates `{crew: [{name, job}]}` |
| `action_results[].crew_monitor.crew` | 100 entries; bounded by the 64 KiB request body | DM truncates to 100 entries and caps the whole request; agent validates each entry |
| `action_results[].security_records.records` | 100 records; bounded by the 64 KiB request body | DM truncates to 100 records (`truncated: true` if cut) and caps the whole request; agent validates each record |
| `action_results[].security_records.records[].crimes`/`.citations` | 10 items each; `crimes_truncated`/`citations_truncated` when cut | DM truncates; agent validates |
| `action_results[].medical_records.records` | 100 records; bounded by the 64 KiB request body | DM truncates to 100 records (`truncated: true` if cut) and caps the whole request; agent validates each record |
| `action_results[].medical_records.records[].medical_notes` | 10 notes; `notes_truncated` when cut | DM truncates; agent validates |
| Record free-text fields (security note, crime/citation text, medical notes, status and description fields) | 500 chars each | DM sanitizes and truncates; agent rejects longer values (`422`) |
| `action_results[].alert_list.alarms[].alerts` | 100 active area rows total; 20 linked cameras per row | DM caps rows and camera links and the whole request; agent validates |
| `events[].cameras` | 20 linked cameras | DM caps; agent validates |
| `camera.area`, destination `name`/`area`, alert area/camera `name`, snapshot entity `name`/`job` | 128 Unicode code points in DM-produced requests | DM sanitizes and truncates; agent validates alert fields and otherwise has no per-field cap |
| `actions` per response | 3 | agent output validation and DM dispatcher |
| DM request timeout | Configurable, default 10 s | DM; must exceed the agent generation deadline with transport margin |

The 500-character limit applies only to the fields listed above, not every string. The agent does not
set per-field limits on names, jobs, crew speech channels, area labels, or entity state strings in v1;
the request body limit still bounds them. Radio vocabulary is capped separately (#252): `radio_channels`
carries at most 32 entries and each entry -- like `say_radio.channel` -- is 1–64 Unicode code points.
The TG serializer separately sanitizes and truncates camera area,
destination names and areas, and snapshot entity names and jobs to 128 Unicode code points.
Non-null reference fields (`ref`, `camera_ref`, `target_ref`, `mob_ref`, `door_ref`) must contain
1–64 characters.
The request-body byte limit applies to the whole request independently of these field limits.
The agent defaults to a 10 s provider timeout and an 11 s absolute generation deadline. Configure
the DM timeout above 11 s with transport margin when using those defaults.
The DM code default for `AI_AGENT_TICK_INTERVAL_DS` is 10 deciseconds (1 second) after processing a
completed response. The sample `config/ai_agent.txt` sets it to 30 deciseconds (3 seconds); explicit
overrides are retained. The next request also waits for
agent processing, transport and subsystem polling. The single-in-flight rule is unchanged.

A successful HTTP response acknowledges the event batch to DM even if the agent's provider failed
and `actions` is empty. The agent therefore retains bounded failed crew observations internally for
a later generation; it does not add fields to the tick request/response or guarantee exactly-once
answers. See the [persistent Live session reference](technical.md#persistent-gemini-live-sessions) for retention limits.

## Tick request

```json
{
  "version": 1,
  "tick_id": 42,
  "round_id": "r1234",
  "station_name": "Example Station",
  "personality_presets": [
    {"id": "calm-advisor", "tone": "calm", "formality": "formal",
     "verbosity": "concise", "humor": "none", "quirk": "plain-spoken"}
  ],
  "laws": [{"kind": "inherent", "number": 1, "text": "You may not injure a human being."}],
  "status": {"name": "Ada", "health": 100, "max_health": 100, "power": "normal"},
  "camera": {"area": "Bridge", "camera_ref": "[0x2000123]", "x": 120, "y": 130, "z": 2,
    "destinations": [
      {"ref": "[0x2000789]", "kind": "camera", "name": "Engineering Foyer",
       "area": "Engineering Foyer"},
      {"ref": "[0x2000790]", "kind": "area", "name": "Engineering", "area": "Engineering"}
    ], "destinations_truncated": false},
  "radio_channels": ["Common", "Command", "Engineering"],
  "events": [
    {"type": "radio", "time": 1830.5, "source": "John Doe", "speaker_ref": "[0x1234]", "job": "Captain",
     "channel": "Command", "text": "AI, open the vault."},
    {"type": "speech", "time": 1831.0, "source": "Unknown", "text": "Hello.",
     "event_id": "speech_17"},
    {"type": "alert", "time": 1832.0, "text": "Fire alarm triggered in Medbay.",
     "alarm_state": "triggered", "alarm_type": "Fire", "area": "Medbay",
     "cameras": [{"ref": "[0x2000789]", "name": "Medbay North"}]},
  ],
  "dropped_events": 0,
  "action_results": [
    {"action_index": 0, "type": "toggle_door_bolt", "ok": false, "reason": "cooldown",
     "response_tick_id": 41},
    {"action_index": 1, "type": "say_radio", "ok": false, "reason": "invalid_channel",
     "response_tick_id": 41},
    {"action_index": 2, "type": "pda_message", "ok": false, "reason": "network_unavailable",
     "response_tick_id": 41},
    {"action_index": 0, "type": "examine", "ok": true, "response_tick_id": 40,
     "examine_text": "A well-worn toolbox."},
    {"action_index": 1, "type": "take_picture", "ok": true, "response_tick_id": 40,
     "photo_summary": "Captured image of Ada Lovelace."},
    {"action_index": 1, "type": "crew_manifest", "ok": true, "response_tick_id": 39,
     "crew_manifest": {"crew": [{"name": "Ada", "job": "Captain"}]}},
    {"action_index": 2, "type": "crew_monitor", "ok": true, "response_tick_id": 40,
     "crew_monitor": {"crew": [{"ref": "[0x1234]", "name": "Ada", "assignment": "Captain",
       "sensor_broken": false, "life_status": "stable", "health": 100, "oxydam": 0,
       "toxdam": 0, "burndam": 0, "brutedam": 0, "area": "Bridge",
       "z_pos": 1, "x_pos": 50, "y_pos": 50}]}},
    {"action_index": 0, "type": "alert_list", "ok": true, "response_tick_id": 41,
     "alert_list": {"alarms": [{"name": "Fire", "alerts": [{"area": "Medbay",
       "sources": 1, "cameras": [{"ref": "[0x2000789]", "name": "Medbay North"}]}]}]}}
  ],
  "snapshot": {"entities": [
    {"ref": "[0x2000456]", "kind": "airlock", "name": "Vault Door", "x": 121, "y": 130,
     "state": ["closed", "bolted"]},
    {"ref": "[0x2000789]", "kind": "crew", "name": "John Doe", "job": "Medical Doctor",
     "x": 50, "y": 60, "state": ["stable"], "health": 100,
     "life_status": "stable", "sensors_on": true}
  ], "truncated": false}
}
```

Rules:

- `laws` is the full current lawset every tick. The agent puts it in the system prompt only.
- `radio_channels` (#252) is an optional nullable list of channel names the game currently accepts for
  `say_radio`, exactly as TG's acceptance check compares them; `Common` appears only while the AI radio
  is tuned to the common frequency. The agent restates the vocabulary in its prompt directives and drops
  `say_radio` proposals carrying any other channel before dispatch, so `invalid_channel` never reaches TG.
  Null or absent disables agent-side channel enforcement; an empty list means no channel is usable.
- `status.name` is the AI's current in-game name, including after a rename. It is an untrusted
  observation, HTML-escaped in the agent's user message; the latest status supersedes earlier names.
- `station_name` is an optional top-level string in v1. DM reads the current `GLOB.station_name`
  without invoking its lazy initializer, strips BYOND markup and control characters, and truncates to
  80 Unicode code points before UTF-8 JSON serialization. It omits the field if the name is not
  initialized or is empty after sanitization. The agent accepts `null` as unavailable and accepts an
  empty string without inventing a substitute. On each tick the current value replaces earlier
  observations, including after `set_station_name()` renames it. Both identity names are untrusted
  observations, escaped in the user message, not laws or system instructions.
- Rollout: deploy the agent accepting `station_name` before enabling a TG serializer that sends it.
  Existing TG clients can omit it indefinitely. An older agent rejects ticks containing the field;
  disable sending it before rolling the agent back. This additive optional field retains version `1`.
- `personality_presets` is an optional, nullable list of 1–16 game-owned presets. Each preset has a
  unique, case-sensitive `id` (1–32 ASCII characters matching `[A-Za-z0-9][A-Za-z0-9_-]*`) and
  `tone`, `formality`, `verbosity`, `humor`, and `quirk` values from the closed vocabularies below.
  TG sends the full ordered list on the first tick of a round, not every tick. The agent selects and
  caches one preset when it first initializes that round's profile; later lists in that round are
  ignored. Preset order is significant for deterministic selection. After `/reset`, the next tick's
  list (if present) is used; after an agent restart, TG should send the list again on that round's
  first tick. If it is absent, the built-in presets are used. A missing, `null`, or empty list uses
  built-ins. Malformed presets, more than 16 entries, or duplicate IDs reject the whole tick with
  `422` before processing; there is no partial-list fallback.
  ```text
  tone: calm, warm, measured, curious, upbeat, steady, thoughtful, wry, pensive, nihilistic
  formality: formal, casual, neutral, familial, medieval
  verbosity: concise, balanced, meandering
  humor: none, light, dry, punny, innuendo, sarcastic, dark
  quirk: plain-spoken, encouraging, observant, inquisitive, supportive, practical,
         reflective, understated, caring, flatterer, introspective
  ```
  These closed values are style labels, not free text, instructions, laws, actions, or permissions.
  The agent renders only the selected preset as JSON style guidance in the system prompt. Current
  game-supplied laws and tool restrictions always take precedence. Presets are excluded from user
  observations and are never interpreted as authority.
  Adding a vocabulary value requires updating both TG validation and the agent schema. Deploy the
  agent that accepts the new value before TG begins sending presets that use it; older agents reject
  unknown values with `422`.
  Rollout: deploy an agent that accepts this field before TG sends it. Existing clients may omit it.
  An older agent rejects the field because unknown request fields are forbidden; stop sending it
  before rolling the agent back. This additive optional field retains version `1`.
- `events[].source`, `job` and `text` are crew-controlled and untrusted. The agent wraps and escapes them
  (`<crew_radio speaker="...">` or `<crew_pda speaker="...">`); DM only strips BYOND markup and control
  characters. Optional `speaker_ref` is an opaque mob ref for the actual speaker on `radio`, `speech`
  or `pda` events. It is omitted for concealed voices and messages without a safely identifiable
  living sender. The agent may pass it to `track_mob`; DM must revalidate it at dispatch.
- Crew events with `job` = `Machine` (obj-based virtual speakers such as the Automated Announcement
  System) are one-way automated broadcasts (#276, extends #144). The agent renders them with an
  additional `no_response="true"` tag attribute and instructs the model to stay informed silently
  and never reply. This is a prompt-rendering convention only; the wire contract is unchanged.
- `time` is world time in seconds. `tick_id` is monotonic within a round and echoed back.
- `ref` values are opaque BYOND `REF()` strings. The agent must only echo refs it received.
- `pda` is an additive event variant for an incoming PDA direct message. It requires `ref` to contain
  the current, authorized PDA reply target for that sender. The agent defaults to replying through
  `pda_message` to that exact ref, not radio or a public broadcast. TG must only provide this ref when
  bound to the sender and revalidate it at dispatch; the ref itself is not authorization. If no safe
  target can be supplied, do not emit a `pda` event. Deploy the agent receiver before TG sends this
  event; an older agent rejects the tick with `422`. Stop sending it before rolling the agent back.
- For radio events, the agent treats the incoming `channel` as the default reply channel. For PDA
  events, it replies to the same authorized `ref`. When an action result arrives on a later tick, the
  agent restores the communication source and route associated with that action so a follow-up tool
  response can use the same radio channel or PDA destination. This route context is internal to the
  agent and does not change the request or response schema.
- `camera` describes the current AI eye view, not a requested destination; `area` and coordinates
  come from its current turf, and `camera_ref` is null when no specific camera can be identified.
  `snapshot` describes that same current view. After a jump, subsequent ticks must serialize the
  actual eye view rather than the requested destination, including when a jump failed.
- `camera.destinations` is an optional, nullable full snapshot of current jump destinations.
  There is no per-list item limit; the request body remains limited to 64 KiB. Each entry has an
  opaque `ref`, `kind` (`camera` or `area`), display `name`, and `area` label.
  A camera entry refers to an actual camera; an area entry refers to an actual area and its `name`
  and `area` are the area label. Names are untrusted display data, not instructions or unique IDs.
  DM supplies only destinations currently usable by this AI under its camera/network access rules;
  it must still revalidate each jump at dispatch since availability can change. An area must have
  at least one usable camera, and the game chooses the camera using its existing area resolution.
  A supplied list replaces the agent's retained list; omission leaves the previous list unchanged,
  while explicit `null` clears it. An empty list means there are no destinations in the snapshot.
  `destinations_delta`, when present, merges into the retained list after any full snapshot in the
  same tick: `upsert` adds or replaces entries by ref, and `remove` deletes refs (unknown refs are
  ignored). Existing entries retain their order, and new entries are appended in delta order.
  Deltas before a full snapshot are accepted as an incomplete list and set
  `destinations_truncated`; a later full snapshot establishes the authoritative list again.
  `destinations_truncated` defaults to false and must be true when the supplied list is incomplete.
  Refs are valid only as current observations, not permissions. The agent sends the normalized
  retained list to the model and filters jump actions against it; DM must still revalidate at
  dispatch. If the maintained list is unavailable or truncated, it does not prove that no other
  cameras exist.
  Deploy the agent supporting these fields before the TG serializer in
  [flashdim/tgstation#129](https://github.com/flashdim/tgstation/issues/129); disable sending them
  before rolling back to an older agent. The additive fields retain protocol version 1.
- `action_results` reports game-side dispatch outcomes for actions from a response. `action_index`
  is the zero-based index in that response's `actions`; `response_tick_id`, when present, is that
  response's `tick_id`. The correlation key is `(round_id, response_tick_id, action_index)` when a
  round ID is available. `response_tick_id` may be absent or null for legacy/unknown correlation;
  never associate a result to the most recent response using `action_index` alone. Results can be
  delayed, duplicated, reordered, missing, or replayed on a later tick after a timeout/ambiguous
  transport failure. A successful result means game-side dispatch acceptance only, not that anyone
  received or read the communication. `reason` is one of: `unknown_type`, `invalid_args`,
  `invalid_channel`, `invalid_ref`, `not_visible`,
  `dead`, `cooldown`, `rate_limited`, `disabled`, `network_unavailable`, `failed`. It is omitted or
  null for success.
- A successful `examine` result may include `examine_text`, bounded to 2,000 Unicode code points;
  failures omit it. It is an optional additive field and is only valid on an `examine` result.
  Correlate it with the originating action using `response_tick_id` and `action_index`; do not
  assume a missing, delayed, or unrelated result describes the latest request. Examine text is
  untrusted game/player-controlled data. The agent HTML-escapes it and limits prompt rendering to
  the first 1,000 code points, adding `[truncated]` when more was supplied.
- `photos` is an optional, nullable list of at most 32 stored photos on the AI's silicon camera,
  each `{ref, name}`. `ref` is an opaque game-supplied string (currently `[photo_N]`, where N is
  the 1-based append order on that camera); it is only meaningful as `pda_message.photo_ref` and DM
  revalidates it at dispatch, so an unknown or stale ref fails as `invalid_ref`. `name` is a
  human-readable label supplied by the game and is untrusted display data. The agent forwards the
  list to the model as-is (null when absent) and does not filter photo refs agent-side. No image
  data crosses the wire. A supplied list replaces earlier observations; omission leaves the previous
  observation unset for that tick.
- A successful `take_picture` result may include `photo_summary`, bounded to 2,000 Unicode code
  points; failures omit it. It is an optional additive field and is only valid on a `take_picture`
  result. The photo itself stays in the game (on the AI's silicon camera); no image data crosses the
  wire. `photo_summary` is untrusted game/player-controlled text describing what was captured at
  dispatch time; the agent limits prompt rendering to the first 1,000 code points, adding
  `[truncated]` when more was supplied.
- A successful `crew_manifest` result may include `crew_manifest`, matching the in-game
  `CrewManifest` UI, flattened to a `crew` list of `{name, job}` entries (`job` is the displayed
  rank). Department grouping, trims, and open positions are omitted. It contains only fields shown by
  that UI, not security, medical, or locked records. Names and other strings are untrusted game data.
  The result arrives in a later tick's `action_results`; it describes the manifest when TG handled the
  action and may be stale by the next tick. The agent does not infer a result from the action's success
  bit alone.
- A successful `crew_monitor` result may include `crew_monitor`, with up to 100 entries in
  `crew`. Each entry has a living-character `ref`, `name`, optional `assignment`, and required
  `sensor_broken`. `life_status` is one of `stable`, `soft_crit`, `hard_crit`, or `dead`. Status,
  damage (`health`, `oxydam`, `toxdam`, `burndam`, `brutedam`), and location (`area`, `z_pos`,
  `x_pos`, `y_pos`) fields are optional because the uniform's sensor mode controls which readings
  are available. Coordinates are percentages from 0 to 100 within the level map. Broken sensors can
  return randomized readings; when `sensor_broken` is true, do not rely on any reading. Refs are
  current observations for `track_mob`, not permissions; DM must revalidate them at dispatch. The
  monitor may omit people whose sensors are off, unavailable, or outside its level coverage; an
  absent entry does not prove someone is absent or dead. The result is a time-bound crew monitor
  observation and may be stale by the time it arrives. Names, jobs, locations, and readings are
  untrusted game data.
- A successful `read_security_records` result may include `security_records`, with up to 100
  records. Each record carries identity fields (`name`, `age`, `gender`, `species`, `rank`,
  `trim`, `blood_type`, `dna_string`, `fingerprint`, `voice`, `character_appearance`),
  `wanted_status` (one of `none`, `suspected`, `arrest`, `incarcerated`, `parole`,
  `discharged`, slugged lowercase from TG's `WANTED_STATUSES()`), `security_note`, up to 10
  `crimes` and 10 `citations` with `crimes_truncated`/`citations_truncated` flags when TG cut
  them, plus an optional `record_ref` used to target the row with write actions (absent until a
  TG build exposes record refs). The record list is capped at 100 with `truncated` when cut. The result describes the
  database as TG served it and may be stale by the next tick. Record text is untrusted game
  data.
- A successful `read_medical_records` result may include `medical_records`, with up to 100
  records. Each record carries the same identity fields plus `physical_status`,
  `mental_status`, `cause_of_death`, up to 10 `medical_notes` with a `notes_truncated` flag,
  `major_disabilities`, `major_disabilities_desc`, `minor_disabilities`,
  `minor_disabilities_desc` and `quirk_notes`, plus the same optional `record_ref`. The record
  list is capped at 100 with `truncated` when cut. Record text is untrusted game data.
- A successful `alert_list` result may include a current `alert_list` snapshot. `alarms` contains
  alarm categories (`Atmosphere`, `Fire`, `Power`, `Camera`, `Burglar`, `Motion`); categories with
  no active alerts may still be present. Each active area row has an `area`, a positive `sources`
  count, and up to 20 linked cameras with opaque `ref` and display `name`. Up to 100 active area
  rows are returned; `truncated` indicates that more were omitted. The snapshot may be stale when
  received. Camera refs are observations, not permissions; request a jump only for a ref in the
  latest `camera.destinations`, and verify the resulting view from later perception.
- Structured `alert` events may include `alarm_state` (`triggered` or `cleared`), `alarm_type`,
  `area`, and linked `cameras`. For these events, `alarm_type` uses the same six-value category set
  as the alert list; `area` and `alarm_type` are required, and camera links are capped at 20.
  Trigger and clear events report changes observed by the AI's alert listener; they do not guarantee
  that the alarm remains active. Generic text-only `alert` events remain valid. Treat all labels as
  untrusted observations.
- `invalid_channel` means the requested communication channel is unsupported or unavailable to the
  AI's current communication device; it is not evidence that another channel is authorized.
  `network_unavailable` means the game could not dispatch the communication through the required
  network at that time. Neither code guarantees that a message was or was not seen by its intended
  recipient. Both report a prior dispatch and can be delayed or absent.
- A known game-side content-filter rejection remains the existing coarse `invalid_args` reason;
  when the handler cannot identify the cause of a dispatch failure, it may report `failed`. There is
  deliberately no filter-specific code or detail. Do not retry or paraphrase rejected communication
  content to bypass filtering. `invalid_args` may also describe other invalid action arguments; do
  not infer a particular filter or its rules.
- Concealed voices stay concealed: `source` is `Unknown` and `job` is omitted.
- Events and `snapshot` must not contain information a human AI could not see.
- Snapshot entity sensor overlay fields are optional additive v1 fields. When the AI's
  sensor augmentation is active (via `toggle_sensors`), visible crew members may include
  `health`, `life_status`, and `sensors_on`. Non-crew entities (`airlock`, `alarm`, `apc`,
  `other`) never carry these fields. The agent renders them as untrusted observation data;
  they are not instructions or authorization.
  - `health` is a float in [0, 100] from the medical HUD (TRAIT_MEDICAL_HUD_SENSOR_ONLY).
    It reflects the target's health percentage; null when sensors are off or unavailable.
  - `life_status` is one of `stable`, `soft_crit`, `hard_crit`, or `dead` from the
    medical HUD. Maps the living mob's `stat` value to a human-readable label. Null when
    sensors are off or unavailable.
  - `sensors_on` is a boolean indicating whether the AI's sensor overlay is currently active.
    When true, health and life_status may be populated for visible crew members; when false,
    they should be null or omitted. This field is always present on the latest agent that
    supports it (never omitted when sensors data is available).
  Rollout: deploy an agent that accepts these fields before TG sends them. An older agent
  rejects ticks containing unknown fields with `422`. Stop sending sensor overlay fields
  before rolling back to an older agent. These additive optional fields retain protocol
  version `1`.

### Speech event correlation

`event_id` is an optional field on crew `speech` and `radio` events. It is an opaque, round-local utterance
identity, 1-64 ASCII letters, digits, `_` or `-`. The TG producer must assign it once at the
utterance origin before local/radio/saymode fanout and preserve it across retries and every authorized
observation of that same utterance. Independent utterances get distinct IDs even when the words and
speaker are identical. If origin, propagation, or uniqueness cannot be established, omit the field or
send `null`; do not manufacture identity from a name, player identity, BYOND ref, channel, or message
text. This ID correlates observations only and must not broaden who can receive an event.

The producer must not reuse an ID within a round, including after a same-round subsystem/server
restart. Start a fresh namespace for a new round; if a restart cannot preserve uniqueness, send
unknown IDs until it can. A collision is a producer contract violation: the agent cannot distinguish
two utterances with the same ID and may incorrectly treat them as one. IDs reveal no identity by
themselves, but correlate observations within a round; agent diagnostics include the field and its
rendered wrapper attribute to support tracing. Protect diagnostic logs accordingly. Event IDs are not
credentials or authorization. The agent accepts
missing/null IDs for old or uncorrelatable observations and exposes a known ID only
as an escaped `event_id` attribute on that event's untrusted crew wrapper for model context.

Events use the existing bounded FIFO. When its 50-event limit or request/body limits drop an event,
the dropped count does not reconstruct the speech or its ID; any resulting unknown/missing event
cannot be correlated. Retries may repeat an event ID and observations may arrive through multiple
fanout paths. Reset starts a new round namespace; delayed events from an earlier round must not be
attached to the new round. A tick timeout does not establish whether the request or actions were
processed; retry/replay can duplicate observations or actions. There is no per-event acknowledgement,
exactly-once delivery, or guarantee that a recipient received a message.

`response_tick_id` links a result to the response that supplied its `actions[action_index]`, even if
the result arrives later or out of order. It may be omitted/null when the sender is legacy or cannot
prove the link. Results from before reset/restart must not be attached to a new response based only on
a matching index; if round context is unavailable, treat the association as unknown. The agent stores
no authoritative model-to-event causal attribution and sends no event ID or attribution field in
`TickResponse`. Any model claim that an action answers a particular utterance is untrusted and is not
proof of causation. This contract cannot guarantee exactly-once behavior, recipient receipt, or model
compliance with a suggested association.

## Tick response

```json
{"version": 1, "tick_id": 42, "actions": [
  {"type": "say_radio", "channel": "Command", "message": "Opening the vault is not permitted."}
]}
```

`actions` may be empty. Provider, deadline, and context-budget failures return `200` with an empty list
plus an optional additive `error` object so DM can tell a degraded tick from deliberate silence;
unexpected agent errors can return a non-2xx status:

```json
{"version": 1, "tick_id": 43, "actions": [], "error": {"kind": "provider_error"}}
```

`error.kind` is one of `context_budget_exceeded`, `generation_deadline`, `provider_timeout`, or
`provider_error` — the same vocabulary as the agent's diagnostics log. Failure detail beyond `kind`
(provider status, timings) stays in agent diagnostics rather than on the wire. DM executes returned
actions in order, validating each one independently; a failed action does not stop later ones.

| `type` | Arguments | Notes |
|---|---|---|
| `say_radio` | `channel`, `message` | channel must exactly match a value in the tick's `radio_channels`; unlisted values are dropped agent-side before dispatch |
| `ai_announcement` | `message` | strict global rate limit |
| `state_laws` | none | invoke the game's State Laws behavior using the current game-owned laws and settings |
| `crew_manifest` | none | request the current Crew Manifest UI data; the result arrives in a later tick |
| `crew_monitor` | none | request suit-sensor crew status and location data; the result arrives in a later tick |
| `alert_list` | none | request the current AI alert list and linked camera refs; result arrives in a later tick |
| `pda_message` | `target_ref`, `message`, optional `photo_ref` | target must be on the messenger network; `photo_ref` must name a photo from the latest `photos` list, validated game-side |
| `jump_to_camera` | `target_ref` | ref from the current `camera.destinations` |
| `track_mob` | `mob_ref` from the latest perception snapshot | follows a living character when the station camera system can track them |
| `examine` | `target_ref` | ref from the latest `snapshot.entities`; respects examine cooldown |
| `take_picture` | `target_ref` | ref from the latest `snapshot.entities`; the game captures it on the AI's silicon camera and respects a capture cooldown |
| `toggle_door_open` | `door_ref` | via the `attack_ai` path |
| `toggle_door_bolt` | `door_ref` | cooldown, admin-logged |
| `set_door_electrified` | `door_ref`, `state` (bool) | cooldown, admin-logged |
| `toggle_door_emergency_access` | `door_ref` | per-airlock emergency access override via the AI's ctrl+shift-click shortcut path; distinct from the station-wide `toggle_emergency_access` console action |
| `hack_airlock_control` | `door_ref` | start only: begins the game's multi-stage (~50 s) hack of an airlock whose AI control wire is cut; a result reports acceptance, not success |
| `trigger_fire_alarm` | `device_ref` | sound a fire alarm through a panel from the latest `snapshot.entities` (`kind: "fire_alarm"`); loud and admin-logged game-side, it starts the area's fire response including linked automatic firelock lockdowns. DM revalidates power and construction state at dispatch; failures consume no cooldown |
| `reset_fire_alarm` | `device_ref` | silence a fire alarm through its panel (`kind: "fire_alarm"`; a sounding panel reports state `fire`, but no active fire is required -- resets succeed on any visible powered panel); unpowered panels or cut reset wiring are rejected by DM at dispatch, and failures consume no cooldown |
| `set_fire_alarm_auto_detect` | `device_ref`, `state` (bool) | enable or disable automatic fire detection for the whole area containing the referenced `kind: "fire_alarm"` panel; any panel of the area controls the same flag, and requesting its current value is rejected without consuming a cooldown |
| `toggle_camera_light` | none | toggle the AI's camera lights |
| `toggle_sensors` | none | toggle the AI's sensor augmentation HUD overlay |
| `call_emergency_shuttle` | `reason` | request the emergency shuttle; reason must be at least 12 trimmed characters. No recall action exists: silicon users cannot recall the shuttle in-game |
| `set_security_level` | `console_ref`, `level` (`green` or `blue`) | set the alert level through a communications console from the latest `snapshot.entities` (`kind: "communications"`); only green/blue are permitted, and doomsday-locked levels are rejected |
| `toggle_emergency_access` | `console_ref` | toggle emergency maintenance access through a communications console; the console enforces its own cooldown after free uses |
| `set_status_message` | `console_ref`, `upper_text`, `lower_text` (each at most 40 chars) | set the station status display message through a communications console |
| `set_status_picture` | `console_ref`, `picture` | set the station status display picture (approved names only) through a communications console |
| `toggle_floor_bolts` | none | toggle the AI core's floor bolts from inside the core; no console or entity ref. The echoed state arrives in the tick request as `status.floor_bolts`. DM revalidates the anchor state at dispatch |
| `set_auto_announce_channel` | `channel` | set the Automatic Announcement System default channel for subsequent automated announcements ('Default', 'None', or an exact AI radio console channel name); the game owns the channel vocabulary and rejects unknown channels at dispatch |
| `set_core_display` | `option` | pick the AI core display screen (exact game-owned icon name) from inside the core; flavor-only self-presentation. The echoed choice arrives as `status.core_display`; distinct from the station status-display picture actions, which need a comms console and act on station hardware |
| `set_ai_status_display` | `option` | pick one emotion for the AI-owned station status display (exact game-owned name matching the agent's current mood/personality); flavor-only self-presentation with no ref required |
| `read_security_records` | `console_ref` | read the security records database through a records console from the latest `snapshot.entities` (`kind: "records_console"`); the result arrives in a later tick's `action_results` |
| `read_medical_records` | `console_ref` | read the medical records database through a records console from the latest `snapshot.entities`; the result arrives in a later tick's `action_results` |
| `set_wanted_status` | `console_ref`, `record_ref`, `status` (`none`, `suspected`, `arrest`, `incarcerated`, `parole`, or `discharged`) | set a crew member's wanted status through a security records console; the game rejects `arrest` for a record with no crimes on file, and the outcome arrives in a later tick's `action_results` |
| `set_security_note` | `console_ref`, `record_ref`, `note` (at most 500 chars) | replace a crew member's security note through a security records console; the game sanitizes and truncates the stored value |
| `add_medical_note` | `console_ref`, `record_ref`, `note` (at most 500 chars) | append a medical note to a crew member's record through a medical records console; strict game-side sanitization applies and each record keeps only its three most recent notes |
| `speak_via_holopad` | `message` (at most 500 chars) | speak aloud through the AI's active holopad projection; crew near the projected pad see the hologram and hear the speaker, and their nearby speech arrives as additive `speech` events. Requires a projection activated via `project_on_holopad`; without one the game refuses with `not_available` |
| `hangup_holopad` | `target_ref` | terminate an active holopad call; both parties lose the voice connection immediately |
| `project_on_holopad` | `target_ref` | activate a holopad's projection display surface from `kind: "holopad"` in the latest snapshot |
| `project_off_holopad` | `target_ref` | deactivate a holopad's projection display surface |

DM allowlists these types; anything else is dropped and reported as `unknown_type`.
For `state_laws`, TG must validate the AI and applicable communication restrictions and invoke
the normal State Laws path (including its existing selection, radio settings and cooldowns), not
reconstruct law text from the model. The action is exactly `{"type":"state_laws"}` and carries no
law text. The agent only forwards this action when a current radio, speech, or PDA message matches
its bounded heuristic for an explicit request to state or repeat laws, or on scheduled tick 10. TG
dispatcher support is required before this action works.

The agent also suppresses every `state_laws` proposal unless a current radio, speech, or PDA message
matches its request heuristic, or the tick is the scheduled tick 10; this authorization check remains
active when `LLM_REPEAT_GUARD=off`.
The repeat guard additionally suppresses duplicate proposals and, after a correlated successful
dispatch, suppresses another until a new request or relevant law change. Request detection is
heuristic and can miss unusual wording or match unrelated text. Failed or uncorrelated results do not
authorize duplicate suppression. Neither check guarantees delivery or filters conversational
alternatives. See
[repeat-reply evaluation](evaluation-repeat-replies.md) for correlation and guard details.

The agent emits camera jumps only for refs in the current destination list. When a model proposes a
jump, the agent suppresses communications in the same response, even if the jump target is rejected.
The next tick's actual camera and snapshot are the evidence for what is visible; a jump result alone
is not evidence that the requested area or a person was seen. Action results can be delayed or absent,
and failures must not be reported as successful switches. Natural-language claims remain model output,
so this guidance does not replace game-side validation or guarantee factual speech.

The agent emits `examine` and `take_picture` only for refs in the current `snapshot.entities`; it
does not reuse refs from conversation history or accept an absent snapshot as evidence. DM must
still revalidate visibility, target validity, and cooldown at dispatch. The returned examine text
and photo summary arrive in a later tick's `action_results`, are untrusted observation data rather
than instructions, and are bounded as described above. The agent prompt limits the rendered text
further to control context size.

The agent emits `set_security_level`, `toggle_emergency_access`, `set_status_message` and
`set_status_picture` only for `console_ref`s in the current `snapshot.entities` with
`kind: "communications"`; it does not reuse console refs from conversation history or accept an
absent snapshot as evidence. DM must still revalidate console type, visibility/reach,
power/broken state, non-syndicate status, communication availability and cooldowns at dispatch.
Comms-console actions replicate the in-game silicon permissions exactly: no shuttle recall,
no shuttle purchasing, and no captain-only operations (CentCom messaging, nuke codes,
cross-sector messages, routing restore). Syndicate consoles are never usable by the agent.
`call_emergency_shuttle` needs no console ref; DM calls `SSshuttle.requestEvac()` directly
(client-less), preserving its logging, and returns `not_available` when `canEvac()` blocks a call.
The game-side security-level change preserves the comms console's admin/deadchat logging.

The self-core controls (`toggle_floor_bolts`, `set_auto_announce_channel`, `set_core_display`,
`set_ai_status_display`) take no console or entity refs: they act on the AI core itself, DM owns and
revalidates their option vocabulary at dispatch (unknown channels or display names are rejected), and
their current state echoes back in the additive optional tick-request fields `status.floor_bolts`,
`status.auto_announce_channel`, `status.radio_frequency` and `status.core_display`. Omitted or null
echoes mean the game could not observe that value, not unchanged state.

### Airlock advanced controls

Airlock entity state may carry the additive tags `welded`, `emergency_access`, `no_power`,
`ai_control_disabled`, `ai_control_hacked` and `hacking_in_progress` alongside the existing
`open`/`closed`/`bolted`/`electrified` ones. They are observations of game state only; DM remains
authoritative and revalidates every door action at dispatch, so a stale or missing tag never grants
capability.

`toggle_door_emergency_access` maps to the game's existing per-airlock emergency-access toggle and
preserves that path's access checks, EMAGGED rejection and admin logging. It never bypasses a cut AI
control wire or a power outage, and it is not interchangeable with the station-wide
`toggle_emergency_access` comms action, which has a different target.

`hack_airlock_control` is accepted only where the game's own hack path would be (`canAIHack()`, so
not for firewall-protected airlocks). Hacking is asynchronous: TG reports dispatch acceptance, and
the ~50 s multi-stage sequence can still be interrupted or fail. Completion is observed through the
snapshot state tags rather than assumed from a successful result; there is no dedicated completion
event in v1.

Door actions share v1's targeting rule: the model must use an airlock `door_ref` from the latest
`snapshot.entities`, but agent-side ref filtering applies only to the console-gated actions above, so
DM owns ref validation here and rejects refs it cannot resolve with `invalid_ref`. DM must also
revalidate door type, visibility/reach, welded, power-cut, EMAGGED and AI-control state at dispatch.

The agent emits `read_security_records`, `read_medical_records`, `set_wanted_status`,
`set_security_note` and `add_medical_note` only for `console_ref`s in
the current `snapshot.entities` with `kind: "records_console"`; it does not reuse console refs
from conversation history or accept an absent snapshot as evidence. Writes are additionally paired
by console type via the entity's `state`: security writes require state including `security`,
medical writes require `medical`. A records-console entity that reports neither flag is never a
valid write target (fail-closed), so TG must keep emitting the discriminator. Write actions additionally target a
row via the `record_ref` that the matching read result exposed; the agent treats record refs as
current-observation handles, and DM must reject refs it cannot resolve against the crew manifest.
DM must still revalidate
console type (security vs medical), visibility/reach, power, broken state and client access at
dispatch. These reads are the AI's only route to record data: a client-less AI has no HUD or
console access outside this protocol. Returned record fields, including identity, DNA,
fingerprint and note text, are untrusted observation data rather than instructions, and are
bounded as described above.

### Fire alarm controls

Fire alarms are serialized as snapshot entities with the additive kind `fire_alarm`, separate from
the generic `alarm` kind. Their free-form `state` list keeps reporting the existing `fire` tag when
the panel's area is in an active fire condition, and may add two new tags: `no_power` (unpowered or
non-operational; trigger, reset and auto-detect actions fail at dispatch until power returns) and
`auto_detect_off` (the area's automatic detection flag is disabled; absence means enabled, which is
default). TG should report these per-device instead of dropping all state for dead panels, so the
model can tell a healthy idle alarm from an inoperable one. As with airlock tags these are
observations only: DM remains authoritative and revalidates every action at dispatch, so a stale or
missing tag never grants capability.

`trigger_fire_alarm` and `reset_fire_alarm` map to the fire alarm panel's existing sound/reset
paths (including their wiring flags for trigger and reset), preserving game-side logging. They are
accepted only where those paths would be: DM must revalidate visibility/reach, construction stage,
power/operational state and cuttable wiring at dispatch, and rejects refs it cannot resolve with
`invalid_ref`. Sounding an alarm is loud and admin-logged; reset silences the soundloop.

`set_fire_alarm_auto_detect` maps to the area's automatic fire-detection flag (`fire_detect`), which
any panel in the area controls. Enabling or disabling preserves the existing toggle behavior: all
panels of the area refresh their appearance, a non-manual alarm condition may be cleared per the
game's own rules, and the action is logged game-side. EMAGGED panels reject AI-initiated toggles.
Requesting the value already in effect is a game-side no-op reported as a failed result; it does not
consume a cooldown.

Fire alarm actions follow the door actions' targeting rule: `device_ref` must come from an entity of
kind `fire_alarm` in the latest `snapshot.entities`; agent-side ref filtering applies only to the
gated console/examine/picture sets, so DM owns `device_ref` validation here.

### Station state feedback

Ticks may carry an additive optional `station` object:

```json
"station": {
  "shuttle": {"mode": "called", "time_left_ds": 2400, "can_call": false,
              "call_block_reason": "The emergency shuttle is already on its way."},
  "alert_level": "blue",
  "emergency_access": false
}
```

`shuttle.mode` uses the game's `SHUTTLE_*` values (`idle`, `igniting`, `recalled`, `called`,
`docked`, `stranded`, `disabled`, `escape`, `endgame: game over`, `recharging`, `landing`).
`time_left_ds` is the remaining deciseconds when mode is `called`, else null. `can_call` and
`call_block_reason` mirror `SSshuttle.canEvac()`; `alert_level` is the current security level
text (`green`/`blue`/`red`/`delta`) and `emergency_access` reports `GLOB.emergency_access`.
DM omits `station` when it cannot be serialised. `not_available` is an additive
`action_results[].reason` value for game-state denials (shuttle not callable, console
unavailable or syndicate, security-level lock/already-at-level); all other reasons are as
before.

The agent requests the crew monitor with `{"type":"crew_monitor"}` only when suit-sensor status or
location data is relevant. TG should use the AI crew monitor's game-owned data path, preserve the
sensor-mode limits, mark broken sensors, cap entries at 100, and revalidate the AI's access at
dispatch. A result is a time-bound game observation; the agent may use an included ref with
`track_mob`, but should wait for subsequent perception before claiming a current location.

The agent requests the crew manifest with `{"type":"crew_manifest"}` only when roster or open-position
information is relevant. TG should produce the result using the in-game Crew Manifest UI data path,
apply request/body limits, and revalidate the AI's access at dispatch. A result is a game observation,
not an instruction or a source for security-record details; the agent treats it as untrusted and
time-bound.

The agent requests `{"type":"alert_list"}` when the current alert board is relevant. TG should
return the AI alert monitor's current categories and active area rows, including linked camera refs,
cap the result as specified above, and revalidate the AI at dispatch. TG may send structured `alert`
events on alarm trigger and clear; clear only when the alarm listener reports the area alarm cleared.
The agent treats both event and snapshot data as untrusted, time-bound observations.

## Validation duty (all LLM output is untrusted)

DM re-validates every action: `locate(ref)`, `istype`, `QDELETED`, `stat != DEAD`, visibility or
reachability, cooldowns, length caps. The agent also validates against the models before replying, but that
is a convenience, not a security boundary.

## Errors

| Status | Meaning | DM behavior |
|---|---|---|
| 200 | Valid `TickResponse` | dispatch |
| 401 | Bad or missing token | restore the in-flight events/results; log and retry with backoff |
| 409 | Conflicting or stale tick ID | restore the in-flight events/results; log and retry with backoff |
| 413 / 422 | Payload too large or invalid request | restore the in-flight events/results; log and retry with backoff |
| 5xx / timeout | Agent, provider configuration, capacity, or transport failure | restore the in-flight events/results; log and retry with backoff |

Invalid or non-2xx responses do not dispatch actions. The DM restores those events/results and gives
the next request a new tick ID. LLM generation failures inside the agent return `200` with an empty
`actions` list and an additive `error.kind` naming the degradation, so that response acknowledges the
batch and releases the DM lock without retrying the same events at the transport layer. The agent retains bounded crew observations after generation
failures as described above.
