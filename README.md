# Local Coding Agent Runner

Run Claude Code and Codex with local open-weight models on Apple Silicon.

```bash
local-agent up qwen3-coder-30b
local-agent claude
# or:
local-agent codex
```

Local Coding Agent Runner manages supported local inference servers and
configures existing coding-agent CLIs to use them. It handles model lifecycle,
agent-specific endpoints, model aliases, and backend switching without
introducing another coding agent or inference runtime.

The project also includes optional experiments for evaluating which model-agent
configurations are practical on developer hardware.

## Quick Start

```bash
local-agent up qwen3-coder-30b
local-agent claude
local-agent codex
local-agent switch qwen3.5-9b
local-agent status
local-agent down-all
```

## Why This Exists

Running a model locally is not the same as running a coding agent reliably.
Claude Code, Codex, and similar tools have different endpoint, protocol,
authentication, model-name, and startup expectations. A backend that feels fast
in simple chat can still be slow once an agent sends a large initial system
prompt, registers tools, reads repository context, and begins its first real
turn.

On Apple Silicon, model lifecycle also matters. Large open-weight coding models
consume unified memory, and accidentally leaving multiple servers loaded can
make the whole laptop worse. This runner focuses on the glue: start one
backend, point the right agent at it, inspect what is running, switch models,
and stop processes cleanly.

## Supported Routes

| Agent | Route | Lifecycle | Status |
|---|---|---|---|
| Claude Code | Rapid-MLX `/v1/messages` | Managed | Tested in this project |
| Codex CLI | LiteLLM `/v1/responses` | External | Implemented; requires your proxy/profile |
| Codex CLI | LM Studio `/v1/responses` | Managed | Explicit fallback |
| Codex CLI | Rapid-MLX `/v1/responses` | Not yet managed | Supported upstream; not yet validated by this project |

“Tested” means tested by this project with the versions reported by
`local-agent doctor --json`. Upstream support alone is not treated as
validation of this runner.

Codex defaults to the LiteLLM route so it does not surprise-start LM Studio
after Rapid-MLX is already loaded. LiteLLM is an external proxy: start it
yourself or set `LITELLM_BASE_URL`. Use `local-agent codex --backend lmstudio`
only when you intentionally want the managed LM Studio fallback. Direct
Codex-to-Rapid-MLX support is the route to validate next.

## Installation

### Prerequisites

- An Apple Silicon Mac
- Python 3.9 or newer
- Claude Code and/or Codex CLI
- At least one supported inference route:
  - Rapid-MLX on PATH, or `RAPID_MLX_BIN` pointing at the executable
  - LM Studio CLI (`lms`) for the managed Codex fallback
  - An externally managed LiteLLM endpoint for the LiteLLM route

Clone and install the command in an isolated environment:

```bash
git clone https://github.com/lzongren/local-coding-agent-runner.git
cd local-coding-agent-runner
pipx install .
```

Or with uv:

```bash
uv tool install .
```

Inspect the environment before starting a model:

```bash
local-agent doctor
local-agent models
```

## Command Name

The installed command is `local-agent`.

This project intentionally does not install an `llm` command because that name
is already used by Simon Willison's established LLM CLI.

For a shorter personal alias:

```bash
alias lca=local-agent
```

Or, only when you do not use another command named `llm`:

```bash
alias llm=local-agent
```

The `llm` alias can shadow another installation, so it is left to each user.

## Commands

```bash
local-agent up [alias]
local-agent down
local-agent down-all
local-agent status
local-agent logs
local-agent switch <alias>
local-agent claude [args...]
local-agent codex [args...]
local-agent models
```

Codex route selection:

```bash
local-agent codex --backend litellm
local-agent codex --backend lmstudio
```

## Configuration

Common environment variables:

| Variable | Purpose |
|---|---|
| `RAPID_MLX_BIN` | Rapid-MLX executable path. If unset, the runner searches PATH. |
| `LLM_PORT` | Rapid-MLX server port. |
| `LLM_DEFAULT_MODEL` | Default model for `local-agent up` and `local-agent claude`. |
| `RAPID_MLX_LOG` | Rapid-MLX log path. |
| `LLM_CODEX_BACKEND` | Default Codex backend: `litellm` or `lmstudio`. |
| `LLM_CODEX_MODEL` | Model name passed to the Codex backend. |
| `LLM_CODEX_CONTEXT` | LM Studio context length for managed Codex launches. |
| `LMSTUDIO_PORT` | LM Studio server port. |
| `LMSTUDIO_API_KEY` | API key used for LM Studio-compatible requests. |
| `LITELLM_BASE_URL` | Existing LiteLLM proxy URL. |
| `LITELLM_PORT` | LiteLLM port when `LITELLM_BASE_URL` is unset. |
| `LITELLM_MODEL` | Model label for the LiteLLM route. |
| `LITELLM_API_KEY` | API key for the LiteLLM route. |
| `LITELLM_READY_TIMEOUT` | Seconds to wait for LiteLLM readiness. |
| `OPENAI_API_KEY` | Fallback API key for OpenAI-compatible routes. |
| `LOCAL_CODING_AGENT_RUNNER_STATE_DIR` | Managed process state directory. |
| `LOCAL_CODING_AGENT_RUNNER_LOG_DIR` | Managed log directory. |

Run `local-agent help` for command-specific defaults and `local-agent doctor
--json` for detected versions and backend status.

## How It Works

The project connects three kinds of components:

- **Coding-agent clients:** Claude Code and Codex CLI.
- **Optional routing layer:** LiteLLM, when protocol translation or an existing
  proxy configuration is required.
- **Inference servers:** Rapid-MLX and LM Studio, which load and serve local
  model weights.

Current managed routes:

```text
Claude Code ── /v1/messages ── Rapid-MLX ── MLX model

Codex CLI ──── /v1/responses ── LiteLLM ──── configured upstream

Codex CLI ──── /v1/responses ── LM Studio ── local model
```

The runner manages only the components identified as managed in the supported
routes table. LiteLLM is an optional gateway/protocol bridge. LM Studio is an
inference server that also exposes compatible endpoints.

## Experiments

The CLI includes secondary experiment commands for local API probes, coding
agent task runs, SWE-bench prediction validation/evaluation, and HTML report
generation. This first public snapshot intentionally does not include bundled
task suites or raw result artifacts.

```bash
local-agent bench run --config path/to/api-suite.json --out-dir results
local-agent bench tasks --config path/to/task-suite.json --out-dir results
local-agent bench visualize results/*.jsonl --out results/report.html
```

Keep raw `results/` local until they have been checked for paths, prompts,
stdout/stderr, backend logs, and other private data.

## Known Limitations

- Direct Codex CLI to Rapid-MLX `/v1/responses` is not yet managed or validated
  by this runner.
- LiteLLM is treated as an external endpoint; this project does not start or
  configure your LiteLLM process.
- LM Studio is the managed Codex fallback today, but it may be slower than an
  MLX-native route for large first prompts.
- Local SWE-bench evaluation on macOS arm64 can require local Docker image
  builds and substantial disk, CPU, and memory.
- Model quality varies sharply by task; the runner does not claim that local
  open-weight models replace frontier hosted models.

## Development

```bash
git clone https://github.com/lzongren/local-coding-agent-runner.git
cd local-coding-agent-runner
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[dev]'
python3 -m pytest -q
python3 -m compileall src tests
```

## License

MIT. See [LICENSE](LICENSE).
