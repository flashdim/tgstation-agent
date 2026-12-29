# tgstation-agent

An optional LLM service for the AI player in [tgstation](https://github.com/tgstation/tgstation). It reads the AI's current laws, status, camera view, crew messages, alerts, and previous action results, then proposes up to three actions for the game server to validate.

The game integration is **disabled by default**. It must be enabled and configured on the tgstation server before an agent can take part in a round. The game server remains responsible for checking and executing every proposed action.

## How it works

```mermaid
flowchart LR
  subgraph Game["tgstation game server"]
    Buffer["Collect events and current AI view"]
    Send["POST /tick with bearer token"]
    Poll["Poll async HTTP request"]
    Check["Validate each proposed action"]
    Run["Execute allowed actions"]
    Buffer --> Send
    Send -.->|"request handle"| Poll
    Poll --> Check --> Run
    Reset["POST /reset at round start"]
  end

  subgraph Agent["tgstation-agent service"]
    API["Authenticate request"]
    Session["Update this round's context"]
    Infer["Ask configured model for actions"]
    Reply["Return JSON action list"]
    API --> Session --> Infer --> Reply
  end

  Model["Gemini Live or compatible model"]
  Operator["Operator"]

  Send -->|"outbound HTTP; one request at a time"| API
  Infer <-->|"inference request and proposed actions"| Model
  Reply -->|"HTTP response"| Poll
  Reset --> API
  Operator -->|"GET /health; review logs"| API
```

The game server initiates requests to the agent. It does not need an inbound port open for the agent, and the agent does not connect to the game server. The model provider connection is outbound from the agent service.

## What the agent can do

The available actions depend on the deployed game integration, current game state, permissions, and cooldowns. Action execution has a separate game-side **AI Agent Actions** switch. The agent proposes actions; tgstation checks targets and conditions again before execution. A proposal can be rejected or fail.

- **Communicate:** reply on radio, send an AI announcement, or privately reply to an incoming PDA message.
- **Respond to laws:** use the game's State Laws action when allowed.
- **Move its view:** jump to a supplied camera or area, or track a visible crew member.
- **Inspect:** examine a visible entity.
- **Photograph:** capture a photo of a visible entity on the AI's silicon camera; the agent receives a short text confirmation, never the image itself.
- **Operate doors:** open or close a door, bolt or unbolt it, and set or clear its electrification.

The agent can only use targets supplied by the game. The game validates actions against visibility, access, status, and other game rules. The agent receives action outcomes on later ticks so it can adjust its response.

## Start the service

The default model is `gemini-3.5-flash-lite`, served through the Gemini OpenAI-compatible endpoint. You need a Gemini API key and an `AGENT_TOKEN` shared with the game server. Create `.env`, set both values, then start the container:

```bash
cp .env.example .env
# Edit .env and set AGENT_TOKEN and LLM_API_KEY.
docker compose up -d --build
docker compose ps
```

Keep `.env` private and do not commit it. The service is exposed on the Compose network as `http://tgstation-agent:8000`; no host port is published by default. The default model settings are in `.env.example`. Provider/model access, billing, and rate limits depend on your provider account.

### Connect tgstation

The game-side integration is maintained in [flashdim/tgstation](https://github.com/flashdim/tgstation) and remains in development. To use it:

1. Put the agent and game server on the same private Compose network.
2. Pass the same `AGENT_TOKEN` to the game server's environment.
3. Install `config/ai_agent.txt` in the game configuration and include it from `config/config.txt` if needed.
4. Enable the integration in the game configuration and review its action settings before starting a round.

The game integration is disabled by default. When enabled, it can fill an unclaimed AI job if the round's job and spawn requirements are met. Perception and action handling continue to evolve; check the game-side project before relying on a capability in a live deployment.

## Providers

Model names containing `Live` (case-insensitive) are served by the Gemini Live websocket API. Any other model name uses standard OpenAI chat completions against `LLM_BASE_URL` (default `https://generativelanguage.googleapis.com/v1beta/openai/`). To use a compatible OpenAI chat-completions service, set `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` for that provider, and set `LLM_FALLBACK_MODEL` to a compatible model or leave it empty. The endpoint must be reachable from the agent container and support tool calling. For an optional local llama.cpp setup, see [the technical reference](docs/technical.md#optional-local-llamacpp).

For an existing deployment, recreate the service after changing `.env`:

```bash
docker compose up -d --force-recreate tgstation-agent
```

## Operator settings

| Setting | Purpose |
|---|---|
| `AGENT_TOKEN` | Shared bearer token; must match the game server's value |
| `LLM_BASE_URL` | OpenAI-compatible chat-completions endpoint used for non-Live models |
| `LLM_MODEL` | Model to use; defaults to `gemini-3.5-flash-lite`; names containing `Live` use the Gemini Live websocket API |
| `LLM_API_KEY` | Provider credential; required for Gemini cloud models |
| `LLM_FALLBACK_MODEL` | Gemini fallback defaults to `gemini-3.8-live`; set empty to disable |
| `LLM_TIMEOUT_SECONDS` | Provider request timeout; default `9` seconds |
| `LLM_DEADLINE_SECONDS` | Total generation deadline; default `10` seconds |
| `LOG_LEVEL` | `INFO` by default; one of `DEBUG\|INFO\|WARN\|ERROR`; see [health and logs](#health-and-logs) |

Keep the provider timeout shorter than the agent deadline, and configure the game server's request timeout to allow more than the agent deadline plus network overhead. Advanced context, session, summary, and diagnostic settings are documented in the [technical reference](docs/technical.md).

## Health and logs

`GET /health` confirms that the HTTP service is running. It does not verify provider credentials, model access, or whether the game integration is enabled.

```bash
docker compose ps
docker compose logs --tail=100 tgstation-agent
docker compose logs -f tgstation-agent
```

Logs are single lines shaped like `{ISO-8601 UTC}Z LEVEL: DIR (PEER) - tool_call "message" key=value...`, where `DIR` is `TO` or `FROM` and `PEER` is `TGS`, `LLM`, or `AGENT` (agent-internal lines use `-- (AGENT)`). A boot line records the current and fallback model names and endpoints, followed by a tools line listing every exposed action name so you can verify a deployment's capability surface at a glance. A successful tick with no actions can mean the agent chose silence; it can also mean generation failed, since the game-facing response uses an empty action list for both cases. Check the agent logs and game-side action results when diagnosing a round.

`LOG_LEVEL` gates output: `INFO` (default) logs one line per message sent and the per-tick result; `WARN` adds provider fallback switches and timeouts; `ERROR` restricts output to startup failures, provider or TGS unavailability, and crashes; `DEBUG` additionally emits raw JSON request/response bodies with API keys sanitized as `[REDACTED]`. Optional per-tick traffic reports (`LLM_TRAFFIC_REPORT=on`) can include player messages, visible names, or generated text. `DEBUG` and traffic reports can expose player data; restrict access and retention for logs, and enable these settings only when needed. See [Diagnostics and privacy](docs/technical.md#diagnostics-and-privacy) for details.

## Images

CI publishes `ghcr.io/flashdim/tgstation-agent:dev` for `main` and `dev-pr<number>` for pull requests after the smoke test passes. Releases publish version tags and `latest`. To run a pull request image:

```bash
AGENT_TAG=dev-pr9 docker compose pull
AGENT_TAG=dev-pr9 docker compose up
```

If the package is private, authenticate with `docker login ghcr.io` first.

## Further information

- [Technical reference](docs/technical.md): request budgets, context handling, persistent Gemini Live sessions, diagnostics, and optional provider probes.
- [Protocol reference](docs/protocol.md): HTTP endpoints, request/response fields, action results, limits, and replay behavior.
- The game-side configuration sample is `config/ai_agent.txt` in the tgstation repository.
