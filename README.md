# 🤖 Coding Agent

A **local-first AI coding assistant** with a rich TUI, built on:

| Layer | Technology |
|---|---|
| Agent framework | [deepagents](https://github.com/langchain-ai/deepagents) (LangChain / LangGraph) |
| TUI | [Textual](https://textual.textualize.io/) |
| Primary LLM | [llama.cpp](https://github.com/ggerganov/llama.cpp) (local, OpenAI-compatible) |
| Cloud fallback | [OpenRouter](https://openrouter.ai/) (optional) |
| Package manager | [uv](https://docs.astral.sh/uv/) |
| Containerisation | Docker + Compose |

---

## Features

- **Local-first** — runs against your own llama.cpp server by default; no cloud dependency required
- **OpenRouter toggle** — press `Ctrl+R` in the TUI (or pass `--openrouter`) to switch to any cloud model via OpenRouter
- **Subagent methodology** — three specialised subagents keep context clean:
  - `code-writer` — writes and edits source files
  - `code-reviewer` — audits code without modifying it
  - `test-runner` — executes shell commands and returns output
- **Sandboxed execution** — all file I/O and shell commands are confined to `/sandbox`; the agent cannot escape this boundary
- **Task planning** — built-in `write_todos` tool for multi-step task decomposition
- **Headless mode** — pipe tasks in non-interactively for scripted use

---

## Quick Start

### 1. Prerequisites

| Requirement | Notes |
|---|---|
| Docker + Compose | Any recent version |
| llama.cpp server | Running on your host at port 8080 (or configure `LLAMACPP_BASE_URL`) |
| uv | Optional — only needed for local dev outside Docker |

### 2. Configure

```bash
cp .env.example .env
# Edit .env — set LLAMACPP_BASE_URL and optionally OPENROUTER_API_KEY
```

### 3. Build and run (Docker — recommended)

```bash
# Build the image
docker compose build

# Launch the interactive TUI
docker compose up coding-agent

# Run a one-shot headless task
AGENT_TASK="Write a Python fibonacci function and test it" \
  docker compose --profile headless up coding-agent-headless
```

### 4. Local development (uv)

```bash
# Install deps
uv sync

# Run TUI
uv run coding-agent

# Run with OpenRouter
uv run coding-agent --openrouter

# Headless mode
uv run coding-agent --no-tui --task "Create a hello world script"
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Textual TUI  (tui.py)                                      │
│  ┌──────────────────────────┐  ┌────────────────────────┐  │
│  │  MessageLog (chat pane)  │  │  StatusPanel           │  │
│  │  - streaming tokens      │  │  - provider badge      │  │
│  │  - tool call events      │  │  - active todos        │  │
│  └──────────────────────────┘  └────────────────────────┘  │
│  ┌────────────────────────────────────────────────────────┐ │
│  │  Input bar   Enter → send  |  Ctrl+R → toggle router  │ │
│  └────────────────────────────────────────────────────────┘ │
└────────────────────────────┬────────────────────────────────┘
                             │ worker thread (non-blocking)
┌────────────────────────────▼────────────────────────────────┐
│  Main Agent  (deepagents / LangGraph)                       │
│  • write_todos         – task planning                      │
│  • run_shell           – sandboxed shell                    │
│  • list/read/write     – sandboxed file tools               │
│                                                             │
│  ┌─────────────┐  ┌──────────────────┐  ┌───────────────┐  │
│  │ code-writer │  │  code-reviewer   │  │  test-runner  │  │
│  │  subagent   │  │    subagent      │  │   subagent    │  │
│  └─────────────┘  └──────────────────┘  └───────────────┘  │
└─────────────────────────────────────────────────────────────┘
                             │
              ┌──────────────┴──────────────┐
              │                             │
   ┌──────────▼──────────┐      ┌──────────▼──────────┐
   │  llama.cpp (local)  │      │  OpenRouter (cloud)  │
   │  host:8080/v1       │      │  openrouter.ai/v1    │
   └─────────────────────┘      └─────────────────────┘
```

### Sandbox boundary

```
/sandbox/          ← SANDBOX_DIR (Docker volume)
├── ...            ← agent creates files here
└── ...
```

The `FilesystemBackend` from deepagents + path-escape checks in every
tool ensure the agent can **never** read or write outside `/sandbox`.

---

## TUI Key Bindings

| Key | Action |
|---|---|
| `Enter` | Send message |
| `Ctrl+L` | Clear chat history |
| `Ctrl+R` | Toggle between llama.cpp ↔ OpenRouter |
| `Ctrl+C` | Quit |
| `F1` | Show help |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `LLAMACPP_BASE_URL` | `http://host.docker.internal:8080/v1` | llama.cpp server URL |
| `LLAMACPP_MODEL` | `local-model` | Model name sent to llama.cpp |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature |
| `OPENROUTER_API_KEY` | *(empty)* | OpenRouter API key (required for `--openrouter`) |
| `OPENROUTER_MODEL` | `openai/gpt-4o-mini` | OpenRouter model slug |
| `SANDBOX_DIR` | `/sandbox` | Root directory for all agent file I/O |
| `LANGSMITH_TRACING` | *(off)* | Set to `true` to enable LangSmith tracing |
| `LANGSMITH_API_KEY` | *(empty)* | LangSmith API key |

---

## Running llama.cpp

Any llama.cpp server with an OpenAI-compatible API works.
Example using the `llama-server` binary:

```bash
llama-server \
  --model ~/models/mistral-7b-instruct-q4_k_m.gguf \
  --port 8080 \
  --ctx-size 8192 \
  --n-gpu-layers 35
```

Or with Docker:

```bash
docker run -p 8080:8080 \
  -v ~/models:/models \
  ghcr.io/ggerganov/llama.cpp:server \
  -m /models/mistral-7b-instruct-q4_k_m.gguf \
  --port 8080 --host 0.0.0.0
```

---

## Project Structure

```
coding-agent/
├── src/coding_agent/
│   ├── __init__.py      # package metadata
│   ├── agent.py         # agent factory, subagents, sandboxed tools
│   ├── tui.py           # Textual TUI application
│   └── main.py          # CLI entrypoint
├── pyproject.toml       # uv / hatch project config
├── Dockerfile           # multi-stage build
├── docker-compose.yml   # service definitions
└── .env.example         # environment template
```
