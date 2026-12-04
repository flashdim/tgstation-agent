# Copilot Instructions

## Project Context

`tgstation-agent` is a Dockerized LLM agent (Python/FastAPI) that controls the AI player job in
[tgstation](https://github.com/flashdim/tgstation) (flashdim fork) rounds. Work spans two repos:

| Tag | Repo | Contents |
|---|---|---|
| `[LLM]` | `flashdim/tgstation-agent` (this repo) | FastAPI service, LLM adapter, memory, tool schemas |
| `[TG]` | `flashdim/tgstation` | DM code: `SSllm_ai` subsystem, perception serializers, action handlers, config |
| `[TG+LLM]` | both | Protocol, end-to-end tests |

Issue titles carry these tags. Epic: #3. Project board: https://github.com/users/flashdim/projects/4.
Check an issue's parent, sub-issues and "blocked by" links before starting; the protocol issue (#6) blocks most work.

## Architecture (do not deviate without discussion)

- BYOND only makes **outbound** requests (`rustg_http_request_async` via `/datum/http_request`); the game
  server never opens inbound ports for the agent. The agent URL is `http://tgstation-agent:8000` on `private_tg`.
- Flow: DM buffers events -> `SSllm_ai` POSTs `/tick` (laws, camera, events) -> agent calls LLM with tool
  calling -> DM polls the response and dispatches `actions[]`.
- **Single in-flight request lock** in DM; never queue overlapping requests. Never use blocking HTTP in DM.
- Auth: `Authorization: Bearer <AGENT_TOKEN>`; the token is never committed or logged.
- Endpoints: `POST /tick`, `POST /reset`, `GET /health`.

## Security rules

- LLM output is **untrusted**. Every action is validated on the DM side (`locate(ref)`, `istype`, `QDELETED`,
  `stat != DEAD`, visibility/reachability, cooldowns). Never trust the LLM's stated reasoning.
- Crew speech is untrusted data: wrap in delimiters (`<crew_radio speaker="...">`), escape `<`, `>` and quotes.
  AI laws appear only in the system prompt and come from DM, never from crew text.
- No secrets in git. Use `.env` (gitignored) and `.env.example` placeholders.

## tgstation (DM) facts, verified against the fork

- rust-g is pinned at 7.0.0; HTTP wrapper is `code/datums/http.dm` (`/datum/http_request`).
- AI speech reaches the AI via `/mob/living/silicon/ai/relay_speech()` in
  `code/modules/mob/living/silicon/ai/ai.dm` (not `Hear()`).
- Laws: `code/datums/ai_laws/`. Airlocks: `/obj/machinery/door/airlock/attack_ai`.
- AI visibility: `SScameras.is_visible_by_cameras`. Many AI procs assume a `client`; keyless LLM AIs
  (`is_llm_controlled`) need null-safe paths.
- Keep fork changes minimal and in new files where possible (upstream merges); gate behind `config/llm_ai.txt`;
  register new `.dm` files in `tgstation.dme`. Follow the fork's `.github/PULL_REQUEST_TEMPLATE.md`.

## Repo layout

```
agent/                 # FastAPI app (app/), tests/, Dockerfile, requirements*.txt, pyproject.toml
compose.yaml            # agent service on private_tg
.env.example           # config placeholders
.github/workflows/     # ci.yml (ruff, pytest, docker build), commit-lint.yml
```

## Commands

```bash
cd agent && pip install -r requirements-dev.txt
ruff check . && pytest        # lint + tests (run from agent/)
docker build .                # image build
```

## Conventions

- **Conventional Commits** for commits and PR titles: `<type>(<scope>): <description>`;
  types: `feat fix docs style refactor perf test build ci chore revert`.
- Python 3.12, type hints, Pydantic models for payloads, ruff line length 100. Add tests for new endpoints.
- Do not change the protocol shape without updating `docs/protocol.md` and the matching DM issue.
- Copilot customization lives under `.github/`: agents `.agent.md` (`name`, `description`, `tools`), prompts
  `.prompt.md` (`name`, `description`), skills `.github/skills/<name>/SKILL.md`; use `user-invokable` and
  `disable-model-invocation`, not the deprecated `infer`.
- Markdown: ATX headings, fenced code blocks with language; shell scripts use `set -e`. Keep lines under
  120 characters where practical.
