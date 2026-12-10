# Synthetic long-round replay

The replay is an offline-by-default evaluation foundation, not a game simulation. From `agent/`:

```bash
python -m app.replay --seed 23 --provider mock
python -m app.replay --seed 23 --provider mock-live
pytest -q tests/test_replay.py
```

Version 1 of the scenario is the `Scenario` configuration in `app.replay`: `version`, integer
`seed`, `cadence_seconds` and `ticks`. Its generator is code, not an import of captured data.
The default 5,400 one-second ticks represent 90 minutes at the current game cadence. Ticks are
processed immediately, not in real time. The seed fixes synthetic burst contents and the round
personality. Fixed early cases cover quiet ticks, radio and burst, fire, breach, intruder, law
replacement, delimiter injection, malformed tool arguments, multiple actions, a synthetic success
and failure result, and provider failure/recovery. Reset closes and removes the round; the fresh
session is checked and the store is closed. Later quiet ticks exercise bounded history. Shorter
runs intentionally skip cases beyond their limit.

The mock OpenAI path uses the real adapter's tool parser; mock Live uses its real tool validator
and budget with a simulated completion. Neither sends network requests. Both run the real service,
tick models, tool schemas, history, session lifecycle, and action filters. Scripted actions are
not model behavior. Deterministic reports should match for the same configuration, seed, code and
environment except for latency. The CLI disables diagnostic body logging and asynchronous summaries
for repeatability; library callers must control `LLM_DIAGNOSTICS`, `LLM_ROUND_SUMMARY`,
`LLM_REPEAT_GUARD`, and `LLM_UNCHANGED_TICK_GUARD` consistently. Reported latencies are wall-clock
measurements, not simulated game time, and are not deterministic.

## Optional provider runs

These are explicitly opt-in and may incur costs. Only the built-in synthetic scenario is sent;
never adapt the runner to send captured crew data or credentials in observations. Supply credentials
via `LLM_API_KEY`, not command-line arguments. Specify the model, endpoint for OpenAI-compatible
providers, and a maximum number of ticks:

```bash
LLM_API_KEY=... python -m app.replay --provider openai --model MODEL \
  --base-url https://example.invalid/v1 --max-ticks 20
LLM_API_KEY=... python -m app.replay --provider gemini --model MODEL --max-ticks 20
```

Use an authorized endpoint; these examples are placeholders, not provider recommendations.
The max is a hard cap on generation ticks, not a cost guarantee. Context and output limits are
controlled by `--context-tokens` and `--output-tokens` (defaults 131072 and 1024); service and
provider deadlines still apply. There is no automatic paid fallback or mandatory live CI gate.
Provider results, timing, configuration and availability are nondeterministic. The fake malformed
output and fake infrastructure failure apply only to mock modes. Synthetic action results are
fixed fixtures, not feedback from the model or the game; unmatched/missing counts make this visible.

## Interpreting the report

- `outcomes` uses the existing service diagnostic result (`quiet`, `proposed`, `suppressed`,
  `provider_error`, deadline or budget failure), plus unexpected `infrastructure_error`. A quiet
  completion is successful. `injected_outcomes` identifies the two deliberately injected mock
  failures; these are subsets of provider errors, not additional ticks.
- `executed`, `skipped`, `missing_outcomes`, and `incomplete` distinguish truncation, absent
  diagnostic data, and unexpected errors. A truncated run is incomplete even if all its ticks pass.
  `cases` and property check counts show which properties actually ran.
- Properties check the current authoritative law serialization, escaped radio injection, protocol
  action/history bounds, rejected malformed tools, the service's camera destination filter and
  reset state. A zero failure count without a corresponding check is not evidence of success.
  These checks do **not** prove law compliance, safety, authorization, or injection resistance.
  DM remains responsible for target, visibility, permissions and other action validation.
- Proposals are separate from synthetic results. Result `unmatched` includes duplicate, unknown,
  or type-mismatched correlations; `missing` counts proposals without a matched fixture result.
  Even a matched successful result is not proof of delivery.
- Request size is serialized messages plus OpenAI-format tool schemas, measured before dispatch;
  it is **not** the complete provider wire size or a token count, particularly for persistent
  Live sessions. The service uses its provider-specific budget for admission; context and output
  reserves are reported separately. Provider usage is null when not collected, never a measured
  zero. Latency is local process time, not end-to-end game latency. Existing diagnostics provide
  generation outcomes; this report is not a replacement for quantitative telemetry (#67).

The report contains aggregate metadata rather than raw prompts, responses, URLs or keys. Nevertheless,
provider logs, exceptions and infrastructure logs can contain sensitive data. Disable verbose
diagnostics, inspect and restrict access to artifacts before sharing, and never commit real round
data, keys or unreviewed output. The replay makes no calls to BYOND and does not establish actual
game execution: integration belongs to #8. Personality and greeting evaluation belongs to #61,
and comparative provider benchmarks to #64. Extend scenarios with explicitly synthetic examples,
version their semantics, and report untested or missing checks rather than inferring success.
