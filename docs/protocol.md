# DM <-> agent protocol v1

Source of truth: `agent/app/protocol.py` (Pydantic). JSON Schemas are generated into `docs/schema/`
with `cd agent && python -m app.export_schema`; CI fails if they are stale. Any shape change must update
this file, the schemas, and the matching DM issues.

## Transport

- DM is the only initiator (`rustg_http_request_async`). The agent never connects to the game server.
- Every request carries `Authorization: Bearer <AGENT_TOKEN>` and `Content-Type: application/json`.
  Missing or wrong token: `401`. The token is never logged.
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
  is not cached as a successful response and is not appended to history. Concurrent waiters share
  that result; a later identical retry can invoke the provider again unless it has become stale.
  The result is indistinguishable on the wire from a successful empty action list. One generation
  may itself make two provider attempts when the configured 429 fallback is used. Cancelling an
  HTTP waiter does not cancel the shared generation; it continues until completion or deadline.
  If generation itself is cancelled or the process exits, no successful result is recorded and
  a later retry can generate again. Unexpected errors may produce `500` and are not cached.
- This is not exactly-once game execution: receiving the same cached actions twice does not prevent
  DM from dispatching them twice, and an ambiguous acknowledgment does not establish whether an
  action ran. Senders must handle unknown outcomes conservatively rather than blindly redispatch.
  State is in memory only, is not shared across agent processes, and is lost on restart. The
  current TG sender restores events after failures and sends them under a **new** tick ID, so those
  replays cannot be identified here. Stable sender-side request/event correlation and appropriate
  dispatch handling are follow-up work in [#87](https://github.com/flashdim/tgstation-agent/issues/87)
  and [flashdim/tgstation#105](https://github.com/flashdim/tgstation/issues/105); no wire change is
  made by this replay cache.

## Versioning

- `version` is an integer, currently `1`. Both directions carry it.
- Additive, optional fields do not bump the version. Anything else (rename, removal, new required field,
  changed meaning) bumps it. The agent rejects unknown versions with `422`; DM treats a non-2xx or
  unparsable response as "no actions".
- Models use `extra="forbid"`, so unknown fields are rejected rather than ignored. Deploy receiving
  support before a sender emits a new optional field.
- `human_arrival` is an additive event variant in v1. Deploy an agent that accepts it before enabling
  the TG sender. An older agent rejects a tick containing this unknown event type with `422`; disable
  sending it before rolling the agent back. Existing senders that do not emit it remain compatible.
- `pda` is an additive event variant in v1. Deploy an agent that accepts it before enabling the TG
  sender. An older agent rejects a tick containing this unknown event type with `422`; disable sending
  it before rolling the agent back. Existing senders that do not emit it remain compatible.
- `ActionResult.reason` is a closed set. The additive `invalid_channel` and `network_unavailable`
  values retain protocol version 1 because they add accepted values without changing existing
  meanings or request shape. An older agent still rejects either unknown value with `422`; deploy
  receiver support before TG emits them, and disable the new values before rolling the agent back.
  TG may continue using existing reason codes until its dispatcher is updated.
- Speech `event_id` and `action_results[].response_tick_id` are optional request fields. Deploy the
  agent receiver first, then enable emission in flashdim/tgstation#105. Rollback is receiver-first:
  TG stops emitting both fields before rolling the agent back. Existing senders can omit them.
- `state_laws` is an additive v1 action. Deploy TG dispatcher support before the agent emits it;
  older dispatchers drop it as `unknown_type`. Roll back the agent before removing TG support.
- `examine` is an additive v1 action, and `action_results[].examine_text` is an additive optional
  result field. Deploy TG support for the action and result before the agent emits `examine`; older
  agents reject ticks containing `examine_text`, so stop sending it before rolling the agent back.
  Existing clients can omit the result field.

## Limits

| Limit | Value | Enforced by |
|---|---|---|
| Request body | 64 KiB | agent (`413`), DM must cap before sending |
| `events` per tick | 50 (oldest dropped, count in `dropped_events`) | DM buffer |
| `snapshot.entities` | 60 (`truncated: true` if cut) | DM |
| `camera.destinations` and `camera.destinations_delta` | bounded by the 64 KiB request body | agent; DM must cap before sending |
| `laws[].text`, `events[].text`, action `message` fields | 500 chars each | both |
| `station_name` | 80 Unicode code points | DM truncates; agent rejects longer values (`422`) |
| `personality_presets` | 16 presets; preset IDs 1–32 ASCII letters, digits, `_` or `-` (first char alphanumeric); style traits use closed enums | agent |
| Arrival ID | 1-64 ASCII letters, digits, `_` or `-` | agent |
| Speech event ID | 1-64 ASCII letters, digits, `_` or `-` | agent |
| Action result response tick ID | positive integer when present | agent |
| `action_results[].examine_text` | 2,000 Unicode code points | DM truncates; agent rejects longer values (`422`) |
| Arrival name/job | 1-80 Unicode code points when present | DM bounds; agent rejects longer values (`422`) |
| `actions` per response | 3 | agent output validation and DM dispatcher |
| DM request timeout | Configurable, default 10 s | DM; must exceed the agent generation deadline with transport margin |

The 500-character limit applies only to the fields listed above, not every string. Apart from
`station_name`, names, jobs, channels, area labels and entity state strings have no per-field length
limit in v1; the request body limit still bounds them. Non-null reference
fields (`ref`, `camera_ref`, `target_ref`, `mob_ref`, `door_ref`) must contain 1–64 characters.
The request-body byte limit applies to the whole request independently of these field limits.
The agent defaults to a 9 s provider timeout and a 10 s absolute generation deadline. Configure
the DM timeout above 10 s with transport margin when using those defaults.
The coordinated DM default for `AI_AGENT_TICK_INTERVAL_DS` is 10 deciseconds (1 second) after
processing a completed response; explicit overrides are retained. The next request also waits for
agent processing, transport and subsystem polling. The single-in-flight rule is unchanged.

A successful HTTP response acknowledges the event batch to DM even if the agent's provider failed
and `actions` is empty. The agent therefore retains bounded failed crew observations internally for
a later generation; it does not add fields to the tick request/response or guarantee exactly-once
answers. See the [failure-recovery behavior](../README.md#persistent-gemini-live-sessions) for retention limits.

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
  "events": [
    {"type": "radio", "time": 1830.5, "source": "John Doe", "speaker_ref": "[0x1234]", "job": "Captain",
     "channel": "Command", "text": "AI, open the vault."},
    {"type": "speech", "time": 1831.0, "source": "Unknown", "text": "Hello.",
     "event_id": "speech_17"},
    {"type": "human_arrival", "time": 1840.0, "arrival_id": "arrival_17",
     "arrival_kind": "late_join", "arrival_name": "Ada", "arrival_job": "Engineer"}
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
     "examine_text": "A well-worn toolbox."}
  ],
  "snapshot": {"entities": [
    {"ref": "[0x2000456]", "kind": "airlock", "name": "Vault Door", "x": 121, "y": 130,
     "state": ["closed", "bolted"]}
  ], "truncated": false}
}
```

Rules:

- `laws` is the full current lawset every tick. The agent puts it in the system prompt only.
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
  tone: calm, warm, measured, curious, upbeat, steady, thoughtful, wry
  formality: formal, casual, neutral
  verbosity: concise, balanced
  humor: none, light, dry
  quirk: plain-spoken, encouraging, observant, inquisitive, supportive, practical,
         reflective, understated
  ```
  These closed values are style labels, not free text, instructions, laws, actions, or permissions.
  The agent renders only the selected preset as JSON style guidance in the system prompt. Current
  game-supplied laws and tool restrictions always take precedence. Presets are excluded from user
  observations and are never interpreted as authority.
  Rollout: deploy an agent that accepts this field before TG sends it. Existing clients may omit it.
  An older agent rejects the field because unknown request fields are forbidden; stop sending it
  before rolling the agent back. This additive optional field retains version `1`.
- `events[].source`, `job` and `text` are crew-controlled and untrusted. The agent wraps and escapes them
  (`<crew_radio speaker="...">` or `<crew_pda speaker="...">`); DM only strips BYOND markup and control
  characters. Optional `speaker_ref` is an opaque mob ref for the actual speaker on `radio`, `speech`
  or `pda` events. It is omitted for concealed voices and messages without a safely identifiable
  living sender. The agent may pass it to `track_mob`; DM must revalidate it at dispatch.
- `time` is world time in seconds. `tick_id` is monotonic within a round and echoed back.
- `ref` values are opaque BYOND `REF()` strings. The agent must only echo refs it received.
- `pda` is an additive event variant for an incoming PDA direct message. It requires `ref` to contain
  the current, authorized PDA reply target for that sender. The agent defaults to replying through
  `pda_message` to that exact ref, not radio or a public broadcast. TG must only provide this ref when
  bound to the sender and revalidate it at dispatch; the ref itself is not authorization. If no safe
  target can be supplied, do not emit a `pda` event. Deploy the agent receiver before TG sends this
  event; an older agent rejects the tick with `422`. Stop sending it before rolling the agent back.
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

### Human arrival events

`human_arrival` records the first authorized admission of an active human participant to the
current round. `arrival_kind` is `round_start` for participants admitted with the round's initial
roster, or `late_join` for participants first admitted after the round starts. It is an observation,
not a request or instruction to greet anyone. Greeting policy, pending delivery, retries and action
acknowledgements are described below (#60).

- Emit only when game-side rules authorize the AI to know about that participant's admission.
  Do not emit for login alone, observers, non-human-controlled bodies, hidden arrivals, or other
  states that the AI is not permitted to know about. The TG producer enforces authorization; Pydantic
  validation cannot establish that an event is truthful or permitted.
- `arrival_id` is an opaque, monotonically assigned round-local event ID, not a player identifier.
  It must be unique for each eligible admission and stable with the same payload across retry/replay.
  It contains only ASCII letters, digits, `_` and `-`, and is at most 64 characters. Its scope is
  `round_id`, which must uniquely identify the game round; a tick containing any `human_arrival`
  must provide a non-empty `round_id`.
- Repeated delivery of the same admission reuses the same `arrival_id`. A reconnect or respawn does
  not create a new admission; do not emit another event for it. Never send account/client keys,
  ckeys, mind references, persistent identifiers or hidden identity. The receiver can deduplicate
  replays by `(round_id, arrival_id)` but must not infer a player's identity across distinct IDs.
- `arrival_name` is the AI-visible display name and `arrival_job` is the AI-visible job label.
  Each is optional; when present it is non-empty and at most 80 Unicode code points. Omit a value
  that is unavailable, concealed or not authorized. Never replace a missing value with a guess.
  Both values are untrusted player/game observations, not instructions.
- `time` uses the existing world-time seconds. Events appear in FIFO order in `events`; arrival
  events count toward the existing 50-event cap. Existing oldest-drop behavior and `dropped_events`
  apply, and a dropped arrival cannot be inferred or reconstructed by the agent.
- Delivery is best effort. The bounded DM queue may replay an event after an ambiguous failure or
  drop it under overflow/body-size limits. There is no per-event acknowledgement or exactly-once
  guarantee in this contract. Consumer deduplication and pending greeting behavior are separate.
- Arrival-specific fields are optional for existing event types and forbidden on non-arrival events.
  A `human_arrival` requires `arrival_id` and `arrival_kind`, uses `arrival_name`/`arrival_job`
  rather than generic `source`, `job`, `channel`, `ref` or `text`, and must not carry generic event
  content. The entire tick is rejected with `422` if these constraints are violated.

### Private arrival contacts and job guidance

`arrival_contacts` is an optional top-level v1 list (default empty, at most 50 entries). It requires a
nonblank `round_id`, even without an arrival event. This agent-owned extension is the receiver-first
handoff for flashdim/tgstation#89 and communication work in flashdim/tgstation#52 and
flashdim/tgstation#53. **The existing arrival producer does not supply these contacts or directions.**
Deploy this receiver before TG emits the field; disable emission before rolling the receiver back.
Omission remains compatible and means introductions cannot currently be routed. Do not derive a
contact by matching an arrival's display name/job to a snapshot, announcement or PDA directory.

```json
{
  "arrival_contacts": [
    {
      "arrival_id": "arrival_17",
      "target_ref": "[0x2000456]",
      "duties": "Maintain station power.",
      "destination": "Engineering",
      "route": "From your current position, follow the public hall east to Engineering reception."
    }
  ]
}
```

- `arrival_id` refers to an authorized admission in this round, not a persistent player identity.
  A contact alone does not create an arrival or resurrect expired/dropped work.
- `target_ref` is an existing `pda_message` target, **not** a name, account key, new recipient type,
  or grant of authority. TG must establish its binding to the actual arriving participant and its
  current availability under AI visibility, device, messenger-network and communication restrictions.
  Existing handlers accept a registered messenger ref, or a currently camera-visible crew ref with
  exactly one eligible carried messenger. Neither a visible name nor an arbitrary crew ref suffices.
  Omit contacts when concealed, unavailable, ambiguous or unauthorized; repeat current eligible
  contacts on later ticks while an introduction may still be pending.
- TG must revalidate target ownership/binding, reachability, communication permission and cooldowns
  at dispatch; a device can move between observation and execution. If its existing PDA dispatcher
  cannot preserve that recipient binding, TG must not advertise that contact until it can.
  There is no public-radio or announcement fallback. Duplicate contacts for one arrival or a shared
  target across arrivals are ambiguous: the agent offers neither affected arrival for introduction.
- Optional nullable `duties` (500 characters), `destination` (1–80 nonblank characters) and `route`
  (500 characters) contain only **current, authorized, verified** job guidance for that participant,
  their actual job, station/map and starting position. Omit unknown or ambiguous values. Do not
  source them from player claims, name matching, ordinary spawn landmarks, generic map knowledge,
  or a camera label. Spawn landmarks can disappear, multiply or be overridden; they are not reliable
  department destinations. A route additionally requires current topology, access/passability and
  authorization; omit it if those cannot be established. This contract does not prescribe a TG
  pathfinder or expose hidden areas/access information.
- All guidance is bounded untrusted observation text, escaped in user context, never laws or
  instructions. A contact must omit guidance if it cannot verify that the observed arrival job still
  describes the actual participant's current job. The agent additionally withholds all guidance
  without an observed job, and withholds routes without a destination. It does not infer a job,
  destination, route or duties. The prompt requires an honest introduction acknowledging unknown
  information and inviting the player to seek help. Natural-language factuality and law compliance
  remain model policies, not a semantic proof; game-side validation remains required.

### Pending introduction lifecycle

- Both arrival kinds create pending work, keyed by `(round_id, arrival_id)`, independent of
  provider success. Replayed events keep the first observation; changed labels on the same ID do
  not create new work. TG continues suppressing reconnects/respawns for the same participant.
- Each round retains at most 128 pending introductions for 30 minutes of agent monotonic time from
  first observation. New arrivals beyond capacity are dropped, not older pending work. Up to 4,096
  IDs are retained for dedupe until reset; pending overflow IDs are also remembered. Once that
  dedupe capacity is reached, new IDs fail closed until reset rather than evicting old IDs and
  greeting replays again. Capacity drops and expired/uncertain work have content-free diagnostics.
- At most one eligible introduction is offered to the model per generation, with fair rotation
  among eligible pending arrivals. It needs one unambiguous **current** contact and an operational,
  powered, non-carded/non-shunted AI. Laws, cooldowns and urgent communications take priority.
  Quiet generations, ordinary PDA messages, provider failures and unavailable contacts do not
  complete pending work. A candidate allows a greeting follow-up on otherwise unchanged ticks,
  without authorizing unrelated actions, disabling repeat guards or expanding the three-action limit.
- Both providers expose the agent-internal `introduce_arrival` tool (`type`, `arrival_id`, `message`).
  It is **not a DM wire action**. The service accepts only the current candidate's ID, at most once
  per response, and resolves its current contact into an ordinary `pda_message`. Incorrect,
  historical, unavailable or invented arrival IDs are discarded. No target is selected by the model.
  A camera jump suppresses the communication as usual; only a retained final dispatch is tracked.
- Results must match the final `(round_id, response_tick_id, action_index)` and `pda_message` type.
  Legacy uncorrelated, wrong-type/index and duplicate old results do not complete another attempt.
  Unsafe tick ordering disables result correlation for the rest of the session, as with the
  existing response ledger; pending dispatches then expire as uncertain.
  A successful result closes pending work as **dispatch accepted, not receipt/read confirmation**.
  Conflicting results in one batch close it as uncertain. Later results cannot reopen closed work.
- Explicit failures `cooldown`, `rate_limited`, `disabled`, `network_unavailable`, `invalid_ref` and
  `not_visible` allow a retry no sooner than 30 seconds after the result, requiring a fresh contact,
  reevaluation under current laws, and at most three total dispatch attempts. Other failures
  (including `invalid_args`, so filtering is never bypassed by rephrasing, and ambiguous `failed`)
  close the introduction without retry. A failure result can itself be uncertain; retries may
  duplicate a message and do not imply exactly-once delivery.
- A dispatch with no correlated result stays awaiting acknowledgement for up to 60 seconds,
  then closes as uncertain **without blind retransmission**. Delayed/contradictory results,
  transport replay and missing acknowledgements prevent receipt guarantees. Expiry is also checked
  on subsequent ticks; no background sending occurs. State is process-local and lost on restart.
  `/reset` discards both pending and dedupe state; different round IDs never share it.
- The game arrival announcement remains enabled and independent. Arrivals lost to the existing
  event queue/body-size overflow cannot be reconstructed, even if a contact later appears.
  End-to-end dispatch, authorization and receipt need TG implementation and game testing; these
  mocked tests do not establish DM CI success. Coordinate the real communication smoke test with
  #8 rather than duplicating its baseline scenario.

## Tick response

```json
{"version": 1, "tick_id": 42, "actions": [
  {"type": "say_radio", "channel": "Command", "message": "Opening the vault is not permitted."}
]}
```

`actions` may be empty (and is, on any agent-side error). DM executes them in order, validating each one
independently; a failed action does not stop later ones.

| `type` | Arguments | Notes |
|---|---|---|
| `say_radio` | `channel`, `message` | channel must be one the AI headset supports |
| `ai_announcement` | `message` | strict global rate limit |
| `state_laws` | none | invoke the game's State Laws behavior using the current game-owned laws and settings |
| `pda_message` | `target_ref`, `message` | target must be on the messenger network |
| `jump_to_camera` | `target_ref` | ref from the current `camera.destinations` |
| `track_mob` | `mob_ref` from the latest perception snapshot | follows a living character when the station camera system can track them |
| `examine` | `target_ref` | ref from the latest `snapshot.entities`; respects examine cooldown |
| `toggle_door_open` | `door_ref` | via the `attack_ai` path |
| `toggle_door_bolt` | `door_ref` | cooldown, admin-logged |
| `set_door_electrified` | `door_ref`, `state` (bool) | cooldown, admin-logged |

DM allowlists these types; anything else is dropped and reported as `unknown_type`.
For `state_laws`, TG must validate the AI and applicable communication restrictions and invoke
the normal State Laws path (including its existing selection, radio settings and cooldowns), not
reconstruct law text from the model. The action is exactly `{"type":"state_laws"}` and carries no
law text. A compliant and helpful AI should prefer it when asked to state its laws, when consistent
with its current laws. A malfunctioning, noncompliant, hacked, or otherwise unhelpful AI may instead
respond conversationally with paraphrased, fabricated, or false law text. The no-text restriction
applies to the action, not alternative conversational responses. TG dispatcher support is required
before this action works.

The agent's default repeat guard suppresses repeated `state_laws` proposals in one response and,
after a correlated successful dispatch, until the laws change, a law-change event occurs, events
are dropped, or a radio/speech event matches a common State Laws request. Unrelated observations
do not clear the guard.
Request detection is heuristic and can miss implicit or unusual requests; it can also match unrelated
text. Failed or uncorrelated results do not authorize suppression. The guard can be disabled with
`LLM_REPEAT_GUARD=off`; it does not guarantee delivery or filter conversational alternatives. See
[repeat-reply evaluation](evaluation-repeat-replies.md) for correlation and guard details.

The agent emits camera jumps only for refs in the current destination list. When a model proposes a
jump, the agent suppresses communications in the same response, even if the jump target is rejected.
The next tick's actual camera and snapshot are the evidence for what is visible; a jump result alone
is not evidence that the requested area or a person was seen. Action results can be delayed or absent,
and failures must not be reported as successful switches. Natural-language claims remain model output,
so this guidance does not replace game-side validation or guarantee factual speech.

The agent emits `examine` only for refs in the current `snapshot.entities`; it does not reuse refs
from conversation history or accept an absent snapshot as evidence. DM must still revalidate
visibility, target validity, and cooldown at dispatch. The returned examine text arrives in a later
tick's `action_results`, is untrusted observation data rather than instructions, and is bounded as
described above. The agent prompt limits the rendered text further to control context size.

## Validation duty (all LLM output is untrusted)

DM re-validates every action: `locate(ref)`, `istype`, `QDELETED`, `stat != DEAD`, visibility or
reachability, cooldowns, length caps. The agent also validates against the models before replying, but that
is a convenience, not a security boundary.

## Errors

| Status | Meaning | DM behavior |
|---|---|---|
| 200 | Valid `TickResponse` | dispatch |
| 401 | Bad or missing token | log once, back off |
| 413 / 422 | Payload too large or invalid | log, drop the tick |
| 5xx / timeout | Agent or LLM failure | clear the lock, exponential backoff |

LLM failures inside the agent return `200` with an empty `actions` list, so the DM lock is released quickly.
