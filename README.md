# tgstation-agent

An LLM-backed Docker agent that controls the AI player job in [tgstation](https://github.com/flashdim/tgstation)
rounds, so human players can interact with it.

## Architecture

```text
tgstation (DM)  --rustg async HTTP POST /tick-->  tgstation-agent (FastAPI)  -->  LLM
SSai_agent      <--JSON actions (polled)--------                                 (Ollama/vLLM/cloud)
```

BYOND only makes outbound requests, so no inbound ports are opened on the game server.

1. **Buffer** (DM): radio messages, alerts and law changes are queued on the AI mob.
2. **Tick** (DM -> agent): `SSai_agent` sends laws, camera location and events, with a single in-flight request.
3. **Inference** (agent): history is updated and the LLM is called with tool calling / structured output.
4. **Execute** (agent -> DM): the polled response is validated in DM and dispatched to AI procs.

## Quick start

```bash
cp .env.example .env   # set AGENT_TOKEN and LLM_MODEL
docker compose up --build
curl http://localhost:8000/health   # only if you publish the port
```

The service is only exposed on the compose network (`http://tgstation-agent:8000`).

### Connecting tgstation

The DM-side integration is still in development (flashdim/tgstation#45 and flashdim/tgstation#47).
The agent service's `env_file` does not set variables in the tgstation container. When combining
the services in one Compose project, also pass the same token to the game server:

```yaml
services:
  tgstation:
    environment:
      AGENT_TOKEN: ${AGENT_TOKEN:?Set AGENT_TOKEN in .env}
```

Compose reads this value from the project's `.env` for interpolation. Keep it out of tracked
Compose and config files. For an existing tgstation config directory, copy the new sample
`config/ai_agent.txt` if needed and add `$include ai_agent.txt` to `config/config.txt`. The
integration is disabled by default; enabling it alone does not spawn an AI or send requests.

## Images

CI publishes `ghcr.io/flashdim/tgstation-agent:dev` for `main` and `dev-pr<number>` for pull requests from this
repository after the smoke test passes. Releases publish
version tags and `latest`. To test a PR image:

```bash
AGENT_TAG=dev-pr9 docker compose pull && AGENT_TAG=dev-pr9 docker compose up
```

If the package is private, `docker login ghcr.io` first.

See [docs/protocol.md](docs/protocol.md) for the wire protocol and `docs/schema/` for JSON Schemas.

## Configuration

| Variable | Purpose |
|---|---|
| `AGENT_TOKEN` | Shared bearer token; must match the game server's environment |
| `LLM_BASE_URL` | OpenAI-compatible LLM endpoint |
| `LLM_MODEL` | Required model name exposed by the endpoint |
| `LLM_API_KEY` | API key, if required |

The agent currently uses OpenAI-compatible chat completions with tool calling. Ollama, vLLM,
llama.cpp server and compatible hosted APIs can be configured through `LLM_BASE_URL`, `LLM_MODEL`
and `LLM_API_KEY`. Choose a model that supports function/tool calling. The model endpoint must be
reachable from the container.

`POST /tick` and `POST /reset` require `Authorization: Bearer $AGENT_TOKEN`; `GET /health` is public.
Each round ID has isolated, in-memory conversation context, retaining at most 12 request/response
turns. `/reset` clears one round when given a `round_id`, or all rounds when omitted. Context is lost
when the container restarts; durable summaries are tracked separately in issue #5.

## Security

- Never commit `.env` or tokens; use `.env.example` placeholders only.
- The tgstation side validates every action; the agent output is untrusted.
- Crew speech is untrusted data and must be delimited in prompts.

## Development

```bash
cd agent
pip install -r requirements-dev.txt
ruff check . && pytest
```

Commits and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/).

## Roadmap

See the [project board](https://github.com/users/flashdim/projects/4) and epic #3.
Fork-side work lives in [flashdim/tgstation](https://github.com/flashdim/tgstation).
