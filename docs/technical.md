# Technical reference

This document holds implementation detail and opt-in provider probes for maintainers and operators troubleshooting a deployment. The operator overview and setup guide is in [README.md](../README.md).

### Request context budget

Set `LLM_CONTEXT_TOKENS` no higher than the smallest usable context window of the configured
primary **and** fallback models, including any endpoint-specific limits. Recheck it whenever the
provider or either model changes. The default is an operational budget, not model discovery or a
guarantee that an arbitrary endpoint has that window. `LLM_OUTPUT_TOKENS` is reserved within it
and sent as `max_tokens` for OpenAI-compatible chat or `max_output_tokens` for Gemini Live.
Servers must honor that parameter and support tool calls; Live audio and hidden reasoning may
have provider-specific accounting or limits. A server that rejects the parameter fails closed.

Before each generation, the agent serializes a provider-specific request representation with
ASCII-escaped JSON and charges one budget unit per serialized byte, plus 1,024 units of fixed
framing allowance and 64 units per message, plus the output reservation. This includes current
system instructions and laws, current observation and ledger, all retained messages, tool
declarations, and provider-specific setup and framing. It does not call a token-count API. The
byte charge and allowances deliberately overestimate typical text tokenization, including Unicode,
but are **not exact token counts** or a universal upper bound on opaque provider processing,
audio, hidden instructions, or arbitrary tokenizers. Operators must allow further headroom and
validate against their provider/model; provider-side context errors can still occur.

For OpenAI-compatible requests, oldest complete user/assistant pairs are removed first until the request fits. The
existing 12-turn cap still applies. An optional older-context summary is omitted before any raw
history is evicted if it does not fit. Current laws and observation are
never truncated. If even those and the tools do not fit, no generation is sent and the tick
returns the existing empty-action failure response; a warning and `context_budget_exceeded`
diagnostic identify the failure. Successful evictions emit `context.eviction` with
`evicted_turns`, without logging content. Failed attempts do not commit evictions or history and
can be retried. Sessions and their histories remain isolated by round and are cleared by `/reset`
or restart. Persistent Live has a separate retained-context reservation described below; server-side
compression does not replace these request and output limits.

### Older-context summaries

By default, successful ticks schedule a local, asynchronous **extractive**, not model-generated,
summary of successfully committed user observations as complete history pairs are evicted by the
12-turn cap or request budget. It records tick ID, camera area, AI health and power, and up to four
alert/system event texts per observation. Radio/speech event texts, pending failed events, and
laws are never selected; with proactive compaction enabled (below), records may instead carry
compacted proposals (type, channel, short message text, refs) and result outcome flags from the
dropped turns. Alert/system text and
area can nevertheless contain sensitive or player-controlled information: do not assume the summary
is anonymized. Event text and area are length-limited and escaped, and the entire summary is escaped
again in the current user observation under `older_untrusted_summary`. It is never a system message,
law, instruction, verified action result, or current state. Entries carry tick provenance, may be
stale, contradictory, incomplete or incorrect, and are not fact-checked; current perception and
the complete latest game-supplied laws take precedence. Delimiters and prompt wording are not a
security boundary: game-side validation remains essential.

Camera areas and destination names, and snapshot entity names, jobs and states are escaped in
user observations, including retained history. Opaque references remain unchanged so the game
can resolve action targets; like all observation data they are untrusted, not instructions.
Escaping and JSON serialization reduce delimiter confusion but cannot guarantee model compliance.

The summary is a FIFO list of complete records capped at 2,048 ASCII-serialized bytes, dropping
oldest records first. Each job reads at most 16,384 bytes of evicted observations; oversize inputs
are skipped rather than partially parsed. At most one job per round runs, with no pending queue:
evictions while it is busy are skipped, not retried. Jobs yield to the event loop, have a one-second
deadline, and cannot delay tick generation by awaiting a summarizer or provider. This extraction
uses no extra model calls, credentials, network requests, or provider retries, for either the default
cloud or optional local provider. Sending the bounded summary in later requests can still increase
provider tokens, cost and Live retained context; request budgeting includes its actual serialized
representation, and omits it before evicting raw turns. It is not guaranteed to preserve every event
or to capture observations from an individual input over the job limit.

Summary failures, invalid results, timeouts, input-budget skips, busy skips and budget omissions
leave ticks operational without claiming a successful update; the last valid summary is retained
unless reset or disabled. Metadata-only `round_summary.updated`, `round_summary.failed`,
`round_summary.skipped`, and `round_summary.omitted` diagnostics expose outcomes without logging
summary content. For safe inspection, use those diagnostics at the default `LOG_LEVEL=INFO`;
`LOG_LEVEL=DEBUG` and traffic reports can contain summary and other player data even after
redaction, so restrict access and retention and do not share them. No summary-inspection endpoint or
durable storage is provided.

**Proactive compaction** (`LLM_COMPACT_KEEP_TURNS`, default `4`; set to `0` or an invalid value
to disable) keeps only that many recent
observation turns raw per round and folds older complete pairs into the same bounded summary at
retention time, synchronously and deterministically instead of waiting for budget eviction. That
path bypasses the 16,384-byte input ceiling and busy-job skips, never awaits a summarizer or model,
and stays capped at 2,048 serialized bytes with oldest records dropped first; escaping, untrusted
provenance and staleness caveats above apply unchanged. A `context.compaction` diagnostic reports
compacted turns and summary size without content. The knob is independent of `LLM_ROUND_SUMMARY`,
which still governs the asynchronous budget-eviction summaries described here.

**Structured digests** (`LLM_ROUND_DIGEST`, default `on`; agent#238) replace the FIFO record array
on the proactive compaction path with one bounded structured digest folded from the same evicted
observations: a per-area view (latest observed alerts, power/health, and up to three recent
event one-liners per area, plus last-seen entity states) and a rolling per-crew view keyed on
speaker refs (job, last-seen area/tick, up to three trimmed speech lines). Entries expire after 40
ticks without refresh, crew beyond the eight most recently seen drop out, and the whole digest stays
within the same 2,048-byte cap as the record array, riding the identical `older_untrusted_summary`
slot with the same escaping and untrusted-data contract -- all text is extractive and deterministic,
zero model calls, zero network. Folding is synchronous like the record path (no busy-job or
input-ceiling skips), so facts are not lost when the async summarizer would have skipped. Compaction
disabled (`LLM_COMPACT_KEEP_TURNS=0`) keeps the legacy async record summarizer unchanged; set
`LLM_ROUND_DIGEST=off` to roll the compaction path back to the pre-#238 FIFO shape byte-for-byte.

**Model-generated summary refresh** (`LLM_SUMMARY_MODEL`, default `""` = off; agent#239) optionally
re-compacts the same digest with a fallback-pool model after each proactive compaction fold. Set it
to an OpenAI-compatible chat-model name served by `LLM_BASE_URL` (default Gemini, e.g.
`gemini-3.5-flash-lite` from the separate free-tier quota pool); unset keeps the extractive digest
byte-for-byte with zero model calls, credentials or network requests. The refresh is strictly
background: the tick response always carries the extractive digest first, the model result only
replaces it after strict schema validation (any structural violation, timeout, quota error or stale
fold discards the whole result and keeps the last valid extractive digest), accepted text passes
the same escaping and caps as extractive records, and one process-wide call is in flight at a time
(`LLM_SUMMARY_CONCURRENCY`, default `1`) so summarization can never starve primary 429 fallbacks.
Folds that arrive mid-refresh queue exactly one re-run with the newest evicted turns. Knobs:
`LLM_SUMMARY_TIMEOUT_SECONDS` (default 8) and `LLM_SUMMARY_MAX_OUTPUT_TOKENS` (default 512, capped
at 2048). Outcomes surface as metadata-only `round_summary.updated` (`producer="model"` with usage)
and `round_summary.skipped`/`failed` diagnostics; nothing here is accounted against the primary
pacing budget, and summarization traffic counts only against the fallback pool's quota.

Set `LLM_ROUND_SUMMARY=off` before startup to disable collection and injection. If changed in a
running process, the next tick for each round clears its local summary and invalidates its job.
Targeted `/reset` clears that round; global `/reset` and shutdown clear all rounds, cancel jobs and
reject late results, including when a round ID is reused. Restart loses all local summaries. Reset
cannot erase content already sent to a provider, its logs, or provider-managed Live context; provider
retention policies still apply. In-flight inputs may remain in memory until cancellation finishes.

### Persistent Gemini Live sessions

The HTTP service owns one Live conversation per round, including the shared default round for missing
`round_id`. Consecutive ticks send only the new observation and action-result ledger, not the retained
local history. Other rounds and OpenAI-compatible requests do not share Live connections. A dedicated
task owns each SDK connection and its cleanup; ticks are serialized, and identical tick replays reuse
the existing result rather than sending another turn.

Before generation, the service compares each tick with the last successfully handled context for that
round. If laws, status, station, camera position/destinations, and visible snapshot are unchanged and
there are no events, action results, retained failed events, or pending follow-up work, it returns an
empty successful response without calling the model. Scheduled opening ticks 9 and 10 always reach
the model. A failed generation forces a retry on the next tick. Skips are reported as
`tick_diff.skipped`; the comparison state is in memory and resets with the round session.

Current laws are setup-time system instructions. This implementation does **not** assume an in-session
instruction-update API: any system-instruction change, including an empty lawset, discards the old
connection and resumption handle before generation. To keep that cold start rare (#241), the system
instruction is a per-round constant apart from law edits and personality: scheduled-behavior hints, the
PDA-reply policy and the camera-destination policy ride in `current_tick_directives` inside the latest
user message instead, scoped to that tick by an explicit trust carve-out. Build-time attribution
(`prompt.system_segments`) logs which dynamic segment changed when the instruction does. Cold starts do not replay old conversation history.
The current observation, current laws and bounded communication ledger remain available; older
conversational context may be lost. Tool replies acknowledge validated proposals as **not executed**.
Actions are published only after turn completion; the game still validates and executes them.

Ordinary conversational replies use `say_radio`, just like other radio speech; native model text,
audio, or transcription is not delivered to players or converted into actions. A Live turn with native
output but no tool calls is a provider error, not a quiet success. Metadata-only `provider.live_output`
diagnostics distinguish `native_output`, `tool_calls`, and genuinely `empty` turns. The prompt asks
the model to end after proposing tools without spoken commentary, but complete turns are still drained
before actions are returned. The OpenAI-compatible provider likewise rejects text-only replies without
tools, reporting metadata-only `provider.output result="native_output"` rather than silently losing them.

After provider failure or generation timeout, the agent retains crew `radio`/`speech` events for the next
generation in that round, including a cold Live connection. The model sees these as older
`pending_events` alongside current laws and perception, not as fresh state. Retention stops after the
next successful generation, including intentional silence; it is not proof of delivery or an
exactly-once retry. Reset/restart discards this buffer. It holds at most 50 events and 64 KiB of serialized
event data, dropping oldest complete tick batches with a warning when full. Under request-budget
pressure, complete history pairs are evicted first, then oldest pending batches; current input and
laws are never truncated. These are internal model-input fields, not new DM wire fields.

Live setup explicitly enables `session_resumption` and `context_window_compression.sliding_window`.
Require `0 < target < trigger < context - output`. The request estimate includes setup, tools, current
laws and input, output reservation, and a full trigger-sized reservation for provider-managed context.
An oversized current request fails closed, without truncating laws or observation. Compression is a
provider-managed sliding window, not a semantic summary or a guarantee that particular observations
survive. It does not make old laws or crew content authoritative. The separate local summary above
is included in the current observation, including after a cold Live rotation.
Reported prompt/output usage informs the retained-context safety estimate. When usage is unavailable,
the estimate grows conservatively from serialized input, reserved output and tool replies; it does not
assume compression saved anything. Reaching the remaining context safety cap causes a cold rotation,
not replay of the full history. This may discard remote context earlier than the provider would.
Two size fields support token-accounting diagnostics (#245), shape-only and never content: a
successful `provider.live_turn` line reports `request_bytes`, the serialized user message actually
sent that turn, and
`provider.session` connect lines report `system_bytes`, the system instruction at connect time;
neither ever logs content.

Resumption handles are private, bounded, in-memory state, never diagnostics. At safe turn boundaries,
a GoAway or idle connection loss may cause a single reconnect with the latest resumable handle. A sent
turn that fails on a clean transport break keeps the checkpoint the provider issued after its input was
sent, so a later tick resumes that context instead of re-uploading history; a retained checkpoint
rejected at connect triggers one bounded cold retry before the turn fails. A provider timeout keeps a
post-send checkpoint under the same rule; cancellation and shutdown still discard stale work. An
interrupted or protocol-invalid turn is still not automatically replayed or resumed: its proposals are
discarded and the connection/handle cleared. A failed reconnect returns empty actions; a later tick or
explicit retry may cold-start. Recovery stays within the provider timeout and total generation deadline.
HTTP waiter cancellation does not cancel shared generation, but reset, generation cancellation and
shutdown discard old work. `/reset` invalidates state before cleanup, so late results and queued old
ticks cannot enter a replacement round. Restart forgets all local context, replay caches and handles;
it does not resume a prior process. Provider-side deletion/retention is governed by Google's service,
not guaranteed by closing a socket or forgetting a handle.

There are at most 64 round states per process. New rounds receive `503` at capacity; reset unused rounds.
Connections and handles otherwise live until reset, shutdown, failure or safety rotation. Use one agent
process for a round; this is not distributed state or exactly-once game dispatch.

SDK/package version, API version and model product name are separate selections. The available package
index and local validation use `google-genai 3.7.0` (the repository range is `>=3.7,<4`), with Live
`v1beta`; no v4 package was available during this implementation. The explicit `v1beta` selection is
important: SDK 3.x defaults to `v1`, where Live is unavailable. Its typed config accepts resumption,
compression and output limits. That is **not** evidence that `gemini-4-live`, `gemini-3.8-live`, or an
arbitrary account accepts every setting. Unsupported model/API/configuration errors fail closed;
there is no silent downgrade disabling compression. Run the opt-in probes against each deployed
primary/fallback model and record the actual SDK version, model, date and outcomes.

Where Live supplies usage metadata, numeric per-turn counts are reported; missing values are unavailable,
not zero. Persistent connections avoid repeated transmission, but retained context can still be
reprocessed and billed each turn. No TPM, token-rate or cost savings are established by this change,
and a per-request context limit does not enforce time-based quotas. Comprehensive telemetry remains
tracked in #67, and long-round replay/benchmarks in #65/#64.

References: [Live session management](https://ai.google.dev/gemini-api/docs/live-api/session-management),
[Live best practices](https://ai.google.dev/gemini-api/docs/live-api/best-practices).

Gemini Live is a separate WebSocket API, not an OpenAI chat-completions transport. The provider
is selected by model name: model names containing `Live` (case-insensitive) use the Live WebSocket
API, while any other model name uses standard OpenAI chat-completions requests against
`LLM_BASE_URL` (default `https://generativelanguage.googleapis.com/v1beta/openai/`). Ollama, vLLM,
llama.cpp server and compatible hosted APIs can instead be configured with a custom `LLM_BASE_URL`,
`LLM_MODEL` and `LLM_API_KEY`. Choose a chat model that supports function/tool calling and an
endpoint reachable from the container. When switching an existing `.env` to a custom endpoint,
clear or replace the Gemini fallback explicitly; a fallback must be supported by that endpoint.

Keep **provider timeout < agent deadline < DM `AI_AGENT_TIMEOUT_SECONDS`**. With the agent defaults
of 10s/11s, configure the game timeout to greater than 11s (its current default is 10s).
The coordinated game default for `AI_AGENT_TICK_INTERVAL_DS` is `10` (1 second), down from `30`.
This is a delay **after processing a completed response**, not a 1-second generation deadline or
start-to-start period. The single-in-flight lock and roughly 1-second subsystem polling granularity
still apply; explicit game configuration overrides the default. Lower intervals increase request
frequency and cost. Do not shorten provider timeouts to compensate for slow inference.
The OpenAI-compatible provider additionally retries transient failures (connection errors, HTTP 5xx)
up to `LLM_TRANSIENT_RETRIES` times (default 1; `0` disables), attempting each retry only while the
remaining generation-deadline budget allows and capping its per-request timeout accordingly. With
`LLM_FALLBACK_TRANSIENT=on`, exhausted transient retries may also switch to the fallback model once.
Fallback is attempted once after an explicit HTTP/API 429 in all cases; Gemini Live performs no
same-model retries. Both providers share the original generation deadline across attempts. Gemini
Live also shares its provider timeout across attempts; the OpenAI-compatible provider applies its
timeout to each request. Fallback is not a switch to a local server, and may also be rate limited.
Provider errors log exception type/status plus a bounded, sanitized summary and structured
provider code when the SDK exposes them; raw exception text and
response bodies are not logged. Do not enable HTTP debug logging with production credentials.

`POST /tick` and `POST /reset` require `Authorization: Bearer $AGENT_TOKEN`; `GET /health` is public.
Each round ID has isolated, in-memory conversation context, retaining at most 12 local request/response
turns (Live additionally manages remote context). `/reset` clears one round when given a `round_id`,
or all rounds when omitted. Context is lost
when the container restarts; durable summaries are tracked separately in issue #5. Identical tick
replays share a bounded in-memory response cache; conflicts and stale IDs return `409`. This does not
ensure exactly-once game execution or deduplicate restored events sent under a new tick ID. See
[protocol replay behavior](docs/protocol.md#tick-replay-behavior) for reset, failure and eviction details.

### Quota-aware pacing and failure backoff

Live rounds on the free tier can be silently throttled: turns die mid-stream as transport drops
with no HTTP 429, while console TPM gauges pinball against the limit line (issue #257). Two
optional guards turn that sawtooth into logged, declined work instead of wasted quota:

- **TPM pacer** (`LLM_TPM_BUDGET`, `LLM_TPM_WINDOW_SECONDS`, default 87,000 tokens/60s).
  Before each generation the agent reserves the session's last measured input cost —
  `prompt_token_count` minus `cached_content_token_count` (issue #259: production TPM gauges
  read well below raw prompt figures on turns reporting cached content, so reserving the raw
  number overbooks the window and declines turns with real headroom), scaled by
  `LLM_TPM_BILLING_RATIO` — into a rolling one-minute window; a turn that would push
  projected usage past the budget is declined without calling the provider. Gemini documents
  65,000 input TPM for `gemini-4-live` on the free tier, but observed enforcement has run lower
  (~52-60K) with silent drops above it; because reservations now scale with the billing ratio,
  the default window is higher than the documented ceiling — calibrated 2026-12-29 against a
  live round-start meteor storm, where 87,000 capped bursts without dropping steady-state turns. Turns before a session's first usage report pass
  through unreserved rather than guessing, an empty window always admits one oversized turn
  so pacing slows an oversized context instead of deadlocking the agent, and each admission is
  re-priced (settled) against the turn's measured post-call usage once it completes, so a
  growing context does not drift under-counted; failed turns keep their estimate, which may
  still have consumed quota.
  `LLM_TPM_RESERVE_MODE` (`marginal`, default; or `net`) picks what one admitted turn reserves
  (#259). Marginal reserves each turn's measured net-of-cached prompt scaled by
  `LLM_TPM_BILLING_RATIO` (default 0.4, #266) — the console's TPM meter has read well below the
  reported usage fields on every round so far (~18K peak for ~40-50K-net cached turns; even two
  admitted turns in one minute peaked at 18K), consistent with Google counting input after its own
  compression/dedup. An earlier growth-based marginal prediction (#261) was superseded: cache-hit
  churn (cached counts swinging 2-10K between turns) inflated the reservation and wedged the pacer
  at one turn per minute. Settlement re-prices each admission against the same scaled measurement,
  in both directions. Net mode keeps reserving the full measured prompt every turn with the ratio
  ignored — the conservative escape hatch if enforcement is ever observed to bill as the raw usage
  fields suggest (set `LLM_TPM_BILLING_RATIO=1.0` for the same effect while keeping marginal's
  downward settlement). Tune the ratio from console evidence; it is an env-only knob. The current
  calibration trail (2026-12-29): 0.5 over-reserved steady turns to ~1 turn/min; 0.25 under-reserved
  cold-cache round-start turns (net ~39-49K reserved as ~10-12K) and invited mid-stream drops for a
  few minutes until the breaker cooled; 0.4 reserves those turns near true billed cost and held a
  30-turns/min storm peak without provider errors.
  Declines log `generation.paced_skip` (`result=tpm_budget`) and return the tick's existing
  degraded response shape with error kind `paced_skip`, so input retention and retry marking
  behave exactly like any other failed generation. The OpenAI-compatible path does not report
  usage, so pacing there is inert until it tracks `prompt_token_count`.
- **Failure breaker** (`LLM_BREAKER_THRESHOLD`, `LLM_BREAKER_BASE_SECONDS`,
  `LLM_BREAKER_MAX_SECONDS`; default 3 failures, 10s base, 120s cap). After that many
  consecutive `provider_error`, `provider_timeout`, or `generation_deadline` outcomes the agent
  declines further generations for a cooldown that doubles per extra consecutive failure, then
  lets one probe through; success resets the streak. Local `context_budget_exceeded` outcomes do
  not count — they are a sizing problem, not provider distress. Opening logs a WARN
  `quota.breaker`; cooldown declines log `generation.paced_skip` with `result=breaker_cooldown`.

Both are wired at startup (`agent.pacing` boot line records the active configuration) and can be
disabled independently by setting their budget/threshold to `0`. They pace *sending*; they do not
reduce per-turn context size, which is what issues #237/#238 address.

## Diagnostics and privacy

The `LOG_LEVEL` environment variable controls application logging (default `INFO`:
`DEBUG < INFO < WARN < ERROR`). Each line is human-readable and single-line: `{ISO-8601 UTC}Z
{LEVEL}: {TO|FROM|--} ({TGS|LLM|AGENT}) - {tool_call} "message" key=value...`, where `TO`/`FROM`
indirection toward or from the game server (`TGS`) or the LLM provider (`LLM`), and `-- (AGENT)`
marks agent-internal events. `WARN` adds provider fallback switches and timeouts; `ERROR` restricts
output to startup failures, provider or TGS unavailability, and crashes; `DEBUG` additionally emits
raw JSON request/response bodies. On successful startup, an `agent.boot` line records the provider,
model and endpoint, followed by an `agent.tools` line that lists every exposed tool name (sorted, as
indexed `tool_NN` fields) plus the count and serialized schema size — a capability check that needs no
tick traffic or DEBUG output. API keys and secret-looking fields are sanitized as `[REDACTED]`,
but `DEBUG` can still contain player text. Recreate the container after changing `.env`.

Set `LLM_TRAFFIC_REPORT=on` to additionally print a readable, single-line report for each validated
tick. It works independently of `LOG_LEVEL`, including at `ERROR`:

```text
2026-12-06T01:23:45.678Z INFO traffic.report request_id="abc" round_id="round-a" tick_id=145 result="proposed" http_status=200 agent_processing_ms=1200 inputs=1 actions=1 prior_results=0 input[0]{type="radio" source="Crew" channel="Common" text="AI, report."} proposed[0]{type="say_radio" message="All clear." channel="Common"}
```

Inputs and actions are grouped by tick, not attributed to one another. `agent_processing_ms` measures
agent-side HTTP processing after the request body has been received through response transmission;
it is not game-to-agent network round-trip or speech-to-game-dispatch latency. A timeout is labeled
with its configured budget when known. `prior_result` entries refer to earlier responses via
`response_tick_id` and `action_index` when provided; game-side acceptance does not prove delivery.
Replayed ticks are identified, and missing action results are not assumed successful.

Traffic reports contain player speech, visible names and generated messages. They are **off by
default** and should only be enabled when appropriate. Configured credentials and sensitive fields
are redacted, control characters are escaped, individual fields are bounded, and reports are
limited to 16,384 characters with omitted entries marked. Redaction cannot guarantee removal of
private content or all secrets. Restrict log access, retention and sharing, and disable the report
after troubleshooting.

Summary records help correlate a tick and understand its outcome and timing without including raw
event text, prompts, or responses. A `tick.event` summary's `source` is the event type; it can also
include a separate channel and a sanitized, game-provided visible speaker name. Those names can
identify players, so summary logs still require appropriate privacy controls and retention. For
example:

```text
2026-12-06T01:23:45.678Z INFO tick.event tick_id=145 source="radio" channel="Common" speaker="Crew"
2026-12-06T01:23:46.678Z WARN generation.result tick_id=146 result="generation_deadline" elapsed_ms=10000 timeout_ms=10000 action_count=0
```

These lines illustrate the current summary format; timestamps, IDs, values, and field order are
examples, and fields vary by event. A completed tick with no proposed actions can be a quiet
success; an empty action list alone does not distinguish that from a timeout or other failure.
Standalone Gemini Live calls emit `provider.phase` summary records for setup, history/input sends and
receive. Persistent round sessions emit metadata-only lifecycle/turn records; they never log raw SDK
events or resumption handles. At `DEBUG` level those records also expose the resumption handle
lifecycle: every checkpoint decision the provider issues (`phase="resume"`: stored, not resumable or
invalid, with the handle length only), deliberate invalidations, a stale-resume cold retry at connect,
each connection teardown with its trigger and whether it destroyed or retained a stored handle
(`phase="teardown"`), and per-session counters of updates seen and stored on every connect line. This distinguishes a provider that never issues
resumable handles from one whose handles are dropped locally. Usage values, where supplied, describe
actual provider counts rather than local budget estimates.

Detailed mode may include request, prompt, response, and provider diagnostic data. Sanitization and
redaction are defense-in-depth and cannot guarantee that sensitive player content will be removed.
Treat detailed logs as potentially containing sensitive player content even after redaction. Restrict
access and sharing accordingly. Detail records include `http.request`, `provider.dispatch`,
`provider.response`, `generation.result`, and `http.response` events. Match `request_id` across
these records; round and tick IDs are included when available. Depending on the event, records can
contain request/response bodies, messages, tool definitions or arguments, model and primary/fallback
attempt, action data, outcome, status, and elapsed time. Provider errors may also include a bounded,
sanitized summary and structured provider code when exposed by the SDK; raw exception text and
response bodies are not logged. Container access logs are disabled, including routine `/health` polls.

Summary lines are bounded to 4,096 characters. Detailed JSON records are bounded to 32,768
characters; oversized records are replaced by a record with a `truncated` marker and partial
`preview`. These limits do not make detailed content safe to retain or share. Configure and review
retention and rotation for the Docker logging driver; application diagnostics do not imply a
particular retention period. To inspect local logs:

```bash
docker compose logs --tail=100 tgstation-agent
docker compose logs -f tgstation-agent
```

Correlated provider attempt and result records can help investigate provider behavior; fallback is
attempted once after an explicit HTTP/API 429 and within the generation deadline. Bounded same-model
retries of transient failures emit `provider.retry` records with a coarse error class, retry number,
backoff sleep, and remaining budget, or a `skipped` reason when no retry fit within it. A
model-proposed action is not proof that the agent accepted it, that the game server accepted it, or
that it was delivered/executed in-game. Check the corresponding agent and game-server outcomes
before drawing conclusions. A quiet successful tick (no proposed actions) is distinct from an error
or timeout, even if both leave no actions to execute. Do not enable raw OpenAI/httpx debug logging
with production credentials; it may bypass application sanitization.

### Optional persistent Live lifecycle probe

Use synthetic data and a dedicated account/key with a known spend limit. This makes billable calls
and does not run by default:

```bash
cd agent
# Set LLM_API_KEY privately; choose actual accessible primary/fallback Live models.
TGAGENT_LIVE_SESSIONS=1 pytest -q -s tests/test_live_session_probe.py
```

Set `LLM_MODEL` explicitly; `LLM_FALLBACK_MODEL` is probed separately when explicitly configured.
`TGAGENT_LIVE_SESSION_TURNS` controls a bounded synthetic sequence (default 16, range 4–64).
The probe uses production system/observation serialization and tools, requires tool proposals,
checks connection reuse, forces rotation at a safe boundary using a supplied resumable handle,
and replaces instructions with an empty current lawset. It prints only SDK/model, turn and numeric
usage (or `unavailable`), not player content or handles. There are no game action executions.

Record a per-model support matrix: SDK and API version, account/date, compression trigger/target,
setup acceptance, multi-turn tool success, safe-boundary resumption, law replacement, and observed
usage. SDK 3.7.0 config validation and deterministic mocks are tested; real model acceptance,
natural GoAway timing, handle expiry and long-round compression retention are **not verified here**.
The forced rotation probe tests reconnect completion, not proof of semantic memory continuity.
To investigate compression, increase turns or lower trigger/target within supported limits and examine
actual prompt-token trends and safety rotations. Acceptance of the compression fields does not prove
compression occurred; missing usage cannot establish it. Do not assert exact content retention, TPM
or cost savings from this probe. Stop on quota errors rather than repeatedly retrying. These results
do not establish in-game readiness or replace #65/#64 replay/benchmark evidence.

### Optional Gemini Live API comparison

To make a small descriptive probe, install the development requirements, set a Gemini API key,
list accessible Live models (comma-separated), and run:

```bash
cd agent
# Set LLM_API_KEY securely in the shell; do not put the key in this file or shell history.
export LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
export GEMINI_LIVE_MODELS=gemini-4-live,gemini-3.8-live
export TGAGENT_LIVE_COMPARE=1
pytest -q -s tests/test_live_api_comparison.py
```

The probe sends three synthetic radio-action requests to each listed Live model by default (set
`TGAGENT_COMPARE_REPEATS` from 1 to 5 to change this). It prints only each model name, elapsed
milliseconds, outcome, error type, HTTP status when available, and count of protocol-validated
actions, plus a WebSocket close code and a bounded, sanitized output transcription when available.
For Live attempts, `connect_ms` reports WebSocket and session setup time; `elapsed_ms` remains
end-to-end because each attempt opens a new session. When a Live close reason names an invalid
request field (for example `setup.tools[0].function_declarations[0].parameters`), only that
restricted field path is reported as `error_field`; other close-reason text is discarded.
It disables application diagnostic payload logging and does not execute proposed actions. The Live
request explicitly selects the `AUDIO` response modality and enables output audio transcription. Its
tool declarations use an allowlisted Gemini schema subset, omitting OpenAI-only keywords such as
`additionalProperties`, `title` and `strict`; returned calls are still validated against the
original action models. It collects
transcription until the response turn completes or a tool call arrives; a tool call ends that attempt,
so any later transcription is not collected. A transcription-only response is reported separately
and fails the tool-call comparison: text is not a validated game action.
`LLM_TIMEOUT_SECONDS` bounds each request and must remain shorter than `LLM_DEADLINE_SECONDS`. Normal unit tests skip the
comparison unless explicitly enabled.

The **LLM integration probes** workflow also includes non-blocking cloud matrix entries on matching
pull requests and manual runs. They require the `GEMINI_API_KEY` Actions secret and skip if the secret
is unavailable (including fork PRs without access to secrets). The `openai-default` entry probes the
default `gemini-3.5-flash-lite` model through standard chat completions; `live-4` and
`live-fallback-model` probe each Live model name through the production Live websocket transport
(9s/10s budgets); `live-comparison` probes the Live API directly, not the production adapter
(10s/11s), and does not compare chat completions.
Check each entry's step result and job summary for success, failure, or skip;
the overall workflow may succeed even if a cloud probe fails. Each production Live model probe sends
up to six requests and the chat-completions probe up to three; the comparison sends up to six more.
These can consume provider quota.

It does not measure cost, sustained load, long history, DM/game behavior, or production reliability.
Compare repeated outcomes and latency, not one successful action.


## Optional local llama.cpp

The `local-llm` profile uses a pinned CPU image and a persistent, read-only `./models` mount.
Download the default **Qwen3-4B-Instruct-2507 Q4_K_M** GGUF first:

```bash
sh tools/download-local-model.sh
```

The script requires `curl` and `sha256sum`. It verifies the pinned SHA-256 before installing the model
atomically as `models/model.gguf`, and rechecks cached files. Interrupted or corrupt downloads fail
explicitly. The checksum pins the content even though the download URL uses a mutable branch.
The [source model](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) is Apache-2.0;
the [quantized artifact](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF)
is distributed separately. Check license terms before substituting models.
To substitute one, pass **both** `MODEL_URL` and `MODEL_SHA256` to the script and move the old
`models/model.gguf` out of the way first. No model weights are committed or bundled in the image.

Set these in `.env` **before** creating the agent:

```dotenv
LLM_BASE_URL=http://tgstation-agent-llm:8080/v1
LLM_MODEL=local
LLM_API_KEY=
LLM_FALLBACK_MODEL=
```

Then start the optional server:

```bash
docker compose --profile local-llm up -d --build
docker compose logs tgstation-agent-llm
```

Allow at least 3 GB disk for the GGUF, additional image space, and roughly 6 GB available RAM for the
4B model; the default 131072-token context needs additional memory, and actual usage varies.
The local server's `--ctx-size` follows `LLM_CONTEXT_TOKENS`; set both according to available
memory and model support before starting. A smaller window may reject even the minimum request.
`LLM_LOCAL_THREADS` defaults to `4`;
`LLM_LOCAL_ALIAS` defaults to `local` and must match `LLM_MODEL`. Missing weights prevent model startup.
The server publishes no host port. Recreating it retains weights; after downloading the model and
pulling the images, inference needs no network download. Remove the specific model file manually when
you want to reclaim its disk space; `docker compose down` does not delete it.

**CPU results are experimental, not real-time defaults.** In an earlier 4-vCPU GitHub runner sample,
Gemini took 0.5–0.8s. These are tiny samples, not compliance or long-round benchmarks.
The CPU probes explicitly use 180s request / 185s generation budgets, which are unsuitable for the
game's default 10 s HTTP timeout. For isolated CPU experiments, set those agent values explicitly;
before any in-game use, measure realistic context and set a longer game timeout too.
Do not increase production budgets just to make a smoke test pass.

GPU overrides are provided but **not hardware-validated in CI**. Vulkan requires `/dev/dri` and
compatible host drivers; CUDA requires an NVIDIA GPU and NVIDIA Container Toolkit:

```bash
docker compose -f compose.yaml -f compose.vulkan.yaml --profile local-llm up -d --build
# Or, instead of Vulkan:
docker compose -f compose.yaml -f compose.cuda.yaml --profile local-llm up -d --build
```

When combining with the tgstation Compose deployment, place both agent services on the same
`private_tg` network as the game; preserve the model mount and profile. Relative paths resolve from
the primary Compose file. No inbound game-server port is added.

## Real-model smoke tests

For offline, seeded 90-minute synthetic replay and bounded opt-in provider evaluation, see
[synthetic long-round replay](docs/evaluation-replay.md). This is separate from the live probes
below and from actual game execution.

`/health` checks the HTTP process, not provider configuration, model readiness or tool calling.
The opt-in test below sends synthetic data through `/tick` and requires a valid, nonempty
`say_radio` action on Common. It never executes a game action. Three samples run by default and
each sample gets up to two independent rolls (`TGAGENT_PROBE_SAMPLES`,
`TGAGENT_PROBE_ROLLS_PER_SAMPLE`); the probe passes on a strict majority of samples, so one
transient miss does not redden CI while systematic failures still do (#220). Each Live roll sends
retained history; each local roll sends one. Samples use separate round IDs, so this is not a
long-round test.

```bash
cd agent
# With dependencies installed, export LLM_BASE_URL, LLM_MODEL and LLM_API_KEY as needed.
# Set gemini-live for a Live model name, or openai for a non-Live model.
# The endpoint must be reachable from this shell; Compose service DNS works only inside its network.
TGAGENT_LIVE_LLM=1 TGAGENT_PROBE_PROVIDER=gemini-live pytest -q -s --log-cli-level=WARNING tests/test_live_llm.py
```

The tests do not load `.env` automatically. With no timeout overrides they use production 10s/11s
budgets; slower isolated CPU runs must explicitly export their longer values.
The **LLM integration probes** workflow validates cloud/CPU/GPU Compose configurations, downloads and
cache failures. It starts CPU models through the actual Compose profile and separately probes the
default chat-completions model and each requested Gemini Live model through the production `/tick`
provider under 9s/10s budgets; Live probes include a second tick in the same round. Each cloud model
is tested with fallback disabled, so a fallback
cannot mask primary failure; fallback selection is covered by mocked tests. Cloud CI needs the
`GEMINI_API_KEY` repository secret and
reports skips when absent. Network/model probes are non-blocking experiments;
check their step results and summaries, not just the overall green workflow.
Normal unit tests skip live inference and use mocks. Full DM end-to-end testing remains tracked in #8,
and representative context growth, law compliance and latency evaluation in #5.
