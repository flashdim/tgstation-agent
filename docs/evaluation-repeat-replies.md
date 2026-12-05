# Repeated-reply evaluation

`agent/tests/test_repeat_replies.py` is a privacy-safe synthetic regression harness for the quiet-tick
sequence in [flashdim/tgstation#104](https://github.com/flashdim/tgstation/issues/104): one radio
question, an assistant `say_radio`, then a later tick with no new events and a successful result for
the earlier action. It runs `AgentService.process_tick` with real `TickRequest`/`Action` models and a
scripted `ActionProvider`, recording each message list supplied to the provider. The measurement
helper reports exact or lexically similar same-channel radio output and whether the provider's input
contained the original question, prior assistant action, current events, and current action result.

The scripted provider deliberately returns the selected actions; this proves the orchestration
accepts and retains the repeated output, not that any real model is likely to repeat it. The
`xfail(strict=False)` expectation documents the missing quiet-tick behavior and will become an XPASS
if a future change prevents the repeat. Cases also exercise a paraphrase, a fresh repeated request,
different speakers/channels, unrelated and emergency events, changed laws/snapshot/status, and
failed, absent, or delayed action results. Their fixtures measure available context and outputs; they
do not decide which communications should be suppressed. In particular, lexical similarity is a
test measurement, not semantic attribution or a safe suppression key. All names, events, and text are
synthetic.

## Provider history formats

The deterministic provider-adapter tests use fake SDK/client sessions and no network calls. Both
providers receive the latest laws in the current system message, then historical user and assistant
turns, followed by the latest tick as a user turn. The OpenAI-compatible provider passes this history
as chat messages. The Gemini Live adapter sends old user/model turns through `send_client_content`
(the assistant role becomes `model`) and sends the latest tick separately through
`send_realtime_input`. In both paths, the service's historical assistant actions are compact JSON
**text**; they are not replayed as structured historical function/tool calls. This difference merits
provider evaluation but does not demonstrate a cause for repeated model output.

## Scope and related work

This focused case complements, rather than replaces, [issue #65](https://github.com/flashdim/tgstation-agent/issues/65)'s
proposed versioned synthetic long-round replay and evaluation framework. The fixtures can be
incorporated into that runner when it lands; they do not introduce a competing scenario format,
long-round runner, telemetry system, or 90-minute replay. This is also not the
[issue #8](https://github.com/flashdim/tgstation-agent/issues/8) game-to-agent-to-game smoke test:
there is no running TG process, actual event capture, action validation/dispatch, or proof that a
successful result means a player heard the message. The repeat is generated on a new service/provider
call in a new tick, not shown to be duplicate input or transport replay. Request idempotency (#89)
would address another question and is not a remedy for a distinct quiet tick. Response suppression or
attribution policy belongs to #90 and is intentionally not implemented here.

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
