# Agent smoke-test fixture

`compose.smoke.yaml` runs the real agent with a deterministic OpenAI-compatible test provider on an
isolated, internal network. It uses synthetic data and a test-only token. Do not connect real rounds,
production credentials, or player data: the mock exposes recent observations to the test network.

Run the agent-side probe with Docker Compose:

```sh
docker compose -p tg-agent-smoke -f compose.smoke.yaml --profile probe run --rm probe
docker compose -p tg-agent-smoke -f compose.smoke.yaml --profile probe down
```

The CI `smoke` job builds and runs this same probe and cleans up the services, including on failure.

The probe makes real HTTP requests to `/reset` and `/tick`. A radio event containing exactly
`[smoke] respond` produces a `say_radio` action with `[smoke] acknowledged`; unrelated ticks are
quiet. It also checks that the agent accepts `invalid_channel` and `network_unavailable` in later
ticks and passes them to the provider.

This is **not** the TG-to-agent-to-TG end-to-end scenario in #8. It does not start TG, verify radio
capture or execution, exercise TG-emitted action results, or test TG's behavior when the agent is
down or returns malformed responses. TG's current AI-agent unit tests use mocked request/response
transport and directly invoke the dispatcher; they do not expose an external cross-process scenario.
A game-side test driver or other verified way to stimulate and observe the real TG pipeline is
needed before the end-to-end issue can be completed.
