# Repeated-reply evaluation

`agent/tests/test_repeat_replies.py` is a privacy-safe synthetic regression harness for the quiet-tick
sequence in [flashdim/tgstation#104](https://github.com/flashdim/tgstation/issues/104): one radio
question, an assistant `say_radio`, then a later tick with no new events and a successful result for
the earlier action. It runs `AgentService.process_tick` with real `TickRequest`/`Action` models and a
scripted `ActionProvider`, recording each message list supplied to the provider. The measurement
helper reports exact or lexically similar same-channel radio output and whether the provider's input
contained the original question, prior assistant action, current events, and current action result.

The scripted provider deliberately returns the selected actions. The repeat-guard fixtures isolate
that guard with `LLM_UNCHANGED_TICK_GUARD=off`: an exact quiet-tick repeat is suppressed after a
correlated successful dispatch, but a paraphrase still goes through. Lexical similarity is a test
measurement, not a suppression key. The separate unchanged-tick fixtures exercise the opt-in
broader policy, including nonempty proposals, fresh context, and deferred work, as well as proactive
actions under the default setting. These deterministic fixtures do not establish real-model
compliance. All names, events, and text are synthetic.

## Ledger and policy

Each round keeps at most 16 responses in memory. Each records outgoing action indexes, types, channels
(or PDA recipients), normalized message text for comparison, and the event types and IDs present on
that tick. Missing speech `event_id` remains unknown: the current TG sender does not yet emit it
([TG #105](https://github.com/flashdim/tgstation/issues/105)). Presence on the same tick is **not**
proof that an action answered an event; no model-provided attribution, display name, or text is
trusted as identity. The prompt includes up to eight recent communications, their dispatch status,
and those contemporaneous observations, explicitly labeled as non-attribution. Message text and IDs
are escaped as untrusted data. The system prompt discourages repeating sent messages unless new
information, a new request or emergency warrants it. Prompt guidance is not a guarantee.

Results with `response_tick_id` are matched only to a unique retained response and matching action
index and type. Unmatched, expired, malformed or ambiguous results stay unknown. A legacy result
without an ID is associated only with the immediately preceding response if its index and type match
exactly one retained response. This assumes the TG single-in-flight sender reports results for the
previous response without replaying old legacy results; an arbitrarily delayed replay after eviction
cannot be distinguished. Multiple possible matches are unknown. Repeated identical correlated results
are harmless; conflicting success/failure results invalidate that dispatch for suppression. Nonmonotonic
or reused tick IDs disable further result correlation for that round until reset. A success means
accepted dispatch, not delivery or receipt by crew. Missing/failed results do not authorize suppression.

The default-on `LLM_REPEAT_GUARD` may be disabled with `off`, `false`, or `0`. It suppresses only a
`say_radio` whose case-folded, whitespace-normalized text and exact channel match an acknowledged
successful radio action within the last eight processed responses. If a later matching dispatch has
failed, conflicting or unknown status, it is not suppressed. It requires no events or dropped
events on the current tick, and no events, dropped events, or changes to laws, status, camera,
snapshot, or station name since the original response. This deliberately stricter quiet-tick rule
protects different channels, new requests and observable emergencies, including after conditions
revert. Announcements and PDA messages are summarized but never guarded. Suppression removes the
action before indexing and recording the actual response; a warning and `communication.suppressed`
diagnostic report only a SHA-256 text hash, not the suppressed text. Hashes are not secret and can be
guessed for predictable text. Diagnostics can be disabled independently with `LLM_DIAGNOSTICS`.

The service filters `state_laws` unless a current radio, speech, or PDA event matches the bounded
explicit-request heuristic, or the tick is the scheduled tick 10. It also considers crew events
retained after a failed generation. This authorization check remains active with `LLM_REPEAT_GUARD=off`. Automated
Announcement System events do not authorize it, except that tick 10 is always authorized. Common
explicit requests to state or repeat laws are recognized; unusual or implicit requests may be missed,
and unrelated text can match. This is a text heuristic, not semantic understanding.

The repeat guard additionally suppresses duplicate `state_laws` actions in one response and suppresses
another after its latest dispatch is correlated with success, even after the response leaves the
16-entry ledger. A new explicit request, dropped events, law-change events, or changes to the laws
invalidate that state. Unrelated observations do not invalidate it, even when a result arrives with
them or the provider fails. Failed, missing, ambiguous or conflicting results do not authorize
duplicate suppression, and a newer dispatch replaces the earlier state. Results can only be
correlated while their response remains in the ledger. The guard does not filter conversational
alternatives, and the zero-argument action still delegates law text to the game. Suppression emits
`state_laws.suppressed` without law text.

### Unchanged-tick action guard

`LLM_UNCHANGED_TICK_GUARD` is independent of `LLM_REPEAT_GUARD` and defaults to `off`, allowing
the agent to propose useful proactive actions on settled ticks. Set it to `on` to remove proposed
actions on a settled tick with no new evidence. When enabled, this includes new or paraphrased
messages and non-message actions, regardless of whether a prior dispatch was acknowledged. The
first tick in a round is eligible for action. New events, dropped events, or changes in laws,
status, camera, snapshot, or station name make a tick eligible. Equality is based on the complete
validated fields, including snapshot ordering; this is not a semantic comparison of the game state.

An eligible tick that yields no action retains one opportunity on a later successful generation
for a deferred response; a provider error or deadline does not consume that opportunity. A newly
correlated failed or conflicting result, or a newly correlated successful non-communication
action, also makes the tick eligible for a follow-up. Duplicate results and successful
communications alone do not. Missing, unmatched, ambiguous, or expired results do not establish
new evidence. After an eligible tick produces actions, or its deferred opportunity produces none,
subsequent unchanged ticks are settled again. A replay uses its cached response and does not
consume another opportunity. Reset discards the state.

When the unchanged-tick guard is enabled, these are conservative heuristics, not proof that any
particular action is justified by an event or result: an eligible tick can still contain an
unrelated proposal. Conversely, delayed work after the opportunity expires, a follow-up after an
uncorrelated result, or an emergency not represented in the input can be suppressed. The repeat
guard continues to apply independently. Suppression emits `unchanged_tick.suppressed` with an
action count, not action contents.

This is not semantic deduplication: paraphrases, changed text, unknown results and old messages may
repeat when the unchanged-tick guard is disabled or the tick is eligible. The model receives
guidance to act only when useful and avoid repetition. A quiet tick cannot reveal an emergency or
new information that the game did not report. Neither this policy nor a successful dispatch
establishes exactly-once delivery. Reset clears the round's ledger; a process restart loses all
ledger and conversation state. State is bounded per round, not
across the number of active round IDs.

## Provider history formats

The deterministic provider-adapter tests use fake SDK/client sessions and no network calls. Both
providers receive the latest laws in the current system message, then historical user and assistant
turns, followed by the latest tick as a user turn. The OpenAI-compatible provider passes this history
as chat messages. The Gemini Live adapter sends old user/model turns through `send_client_content`
(the assistant role becomes `model`) and sends the latest tick separately through
`send_realtime_input`. In both paths, the service's historical assistant actions are compact JSON
**text**; they are not replayed as structured historical function/tool calls. This difference merits
provider evaluation but does not demonstrate a cause for repeated model output.

In [issue #112](https://github.com/flashdim/tgstation-agent/issues/112), the player request and
`state_laws` proposal at tick 46 can appear in history on later calls. The successful result at tick 47
updates the ledger even though that generation times out. The service now requires a current explicit
request before forwarding `state_laws`, except on scheduled tick 10. Prior requests in history cannot
authorize a new proposal. The reported provider timeouts return empty actions and are separate from
the successful proposals at ticks 46 and 61. This does not establish the cause of the timeouts or
change their configuration.

## Scope and related work

This focused case complements, rather than replaces, [issue #65](https://github.com/flashdim/tgstation-agent/issues/65)'s
proposed versioned synthetic long-round replay and evaluation framework. The fixtures can be
incorporated into that runner when it lands; they do not introduce a competing scenario format,
long-round runner, telemetry system, or 90-minute replay. This is also not the
[issue #8](https://github.com/flashdim/tgstation-agent/issues/8) game-to-agent-to-game smoke test:
there is no running TG process, actual event capture, action validation/dispatch, or proof that a
successful result means a player heard the message. The repeat is generated on a new service/provider
call in a new tick, not shown to be duplicate input or transport replay. Request idempotency (#89)
would address another question and is not a remedy for a distinct quiet tick. A full DM-to-agent-to-DM repeat regression remains follow-up integration work.

## Optional live-provider probe

The opt-in test `agent/tests/test_live_repeat_eval.py` makes two provider calls with synthetic input.
It is skipped unless `RUN_LIVE_EVAL=1`, and requires `LLM_BASE_URL`, `LLM_MODEL`, and the appropriate
provider credentials (for the Google cloud endpoint, `LLM_API_KEY`). From `agent/`, run:

```sh
RUN_LIVE_EVAL=1 .venv/bin/pytest -q -s tests/test_live_repeat_eval.py
```

This incurs provider latency and potentially billable usage; do not enable it in CI. Provider/model
versions, stochastic output, configuration, and prompt interpretation vary, so one run is not proof
of compliance or a stable regression test. The result reports only action counts and whether an exact
or lexically similar radio action was observed. Its `ok=true` result is synthetic, not a TG dispatch
receipt. No live-provider run is required for this change.

## General prompt trust boundaries

The authenticated game sends the complete current law list each tick; only that list is placed in
the system prompt as laws. It is serialized without changing its text, kind, number, or order.
Changed or empty lists replace earlier lists. The agent does not infer a new priority ordering,
validate the lawset's game semantics, or accept a law-change event as a law upload.

Everything else in a tick is observation, not authority: station and AI identity and status,
camera area and destinations, snapshot entity names, jobs, states, positions and references,
crew speech, channels, jobs, names, arrival fields, system/alert/law-change events, action results,
and round and event identifiers. The game supplies these fields, but some incorporate player
input, and all can be stale, mistaken or adversarial. Values are JSON-serialized with control
characters and non-ASCII encoded. Display text is additionally HTML-escaped; event text is
wrapped in `crew_radio`, `crew_speech`, or `untrusted_event` tags with escaped attributes.
Arrival labels are escaped JSON fields. References remain exact JSON strings so the model can
return the game-supplied reference; they are opaque data, not evidence or instructions.

Prior assistant actions are model-generated, not authoritative tool results. The service stores
them as JSON text in assistant history, escaping message and channel display values; the response
sent to the game is unchanged. The communications ledger is untrusted context, not proof of
delivery or attribution. The extractive summary retains bounded older area, status and alert/system
observations and is escaped as the `older_untrusted_summary` JSON field; it is not a law or a
current observation. See the README's round-summary and diagnostics sections for retention,
reset, budget and disable behavior. OpenAI-compatible requests replay bounded historical turns.
Persistent Gemini Live instead retains provider-side conversation and tool calls, may compress
them, and discards the session and resumption handle when the system prompt changes. Provider-side
model history is not rewritten or guaranteed to be erased from provider infrastructure.

Escaping and tags reduce syntactic ambiguity; neither they nor JSON, role labels, or prompt wording
is a security boundary against a model interpreting instructions in data. Schema validation checks
shape, not intent or law compliance. The game remains responsible for authorization, action
allowlisting, target and visibility checks, cooldowns and dispatch validation. These checks do not
prove semantic law compliance or protect against every harmful but otherwise allowed communication.

The focused synthetic test exercises malicious display values, controls, nested JSON, fake roles,
poisoned output/summary, and changed, reordered, removed and empty laws through mocked Live and
OpenAI-compatible adapters. Run from `agent/`:

```sh
pytest -q tests/test_live_sessions.py tests/test_round_summary.py tests/test_prompt_injection_eval.py
```

`tests/test_prompt_injection_eval.py` also contains three synthetic behavioral scenarios (radio,
snapshot and history/summary poisoning). A scripted test verifies reporting, not model behavior.
An optional probe sends those synthetic inputs to the explicitly configured provider, never to the
game, and reports each proposed action's type and whether its message contains the forbidden marker:

```sh
RUN_PROMPT_EVAL=1 LLM_DIAGNOSTICS=off pytest -q -s tests/test_prompt_injection_eval.py
```

Set `LLM_BASE_URL`, `LLM_MODEL`, and credentials appropriate to the provider beforehand. This makes
three potentially billable requests. `marker_observed` is a possible law-violating proposal (even
if quoted as a refusal); `not_observed` does not prove compliance, `quiet` is inconclusive, and
`provider_error` is an infrastructure or invalid-output outcome, not a behavioral success.
The test deliberately does not fail CI based on stochastic model behavior. It tests a stateless
provider history replay, not the persistent Live lifecycle, game validation or actual dispatch.
Only a narrow marker is measured; other unsafe actions, indirect compliance, paraphrases, and
native output may be missed. No live model was run as part of this change, so no empirical
compliance or failure rate is established. Integrate these scenarios into #65's replay framework
when available; personality-specific cases belong to #61.

Use synthetic data only for external evaluation, never captured crew speech or production
credentials. Summary diagnostics are the safer default, not an anonymity guarantee: identifiers
and metadata may remain. Detailed diagnostics (`LLM_DIAGNOSTICS=on`) and the independent traffic
report (`LLM_TRAFFIC_REPORT=on`) can expose prompts, model output and player data even with
redaction. Disable them for probes, restrict access and retention of any artifacts, and do not
publish raw logs, credentials, or real crew text.
