# Magnus Agent

A Manus-style autonomous agent with:

- ReAct-style planning and tool-use loop
- Docker-isolated shell and Python sandbox
- Workspace file read, write, edit, list, and search tools
- Git status and diff tools
- Web search and URL retrieval
- Playwright Chromium browser automation
- Persistent plans, memory, and conversation records
- Delegated subagents
- MCP client and MCP server modes
- REST API
- Host-side heretic command integration
- Hugging Face and local OpenAI-compatible model backends
- Resumable model downloader with disk-space planning

This is an independent implementation, not proprietary Manus code.

## Requirements

- Python 3.11 or newer
- Docker with a running daemon
- Node.js if using Node-based MCP servers
- Approximately 120 GB free disk for the default local model set
- A Hugging Face token with access to the selected repositories
- An Abliteration API key for the hosted abliterated models

## Installation

    chmod +x setup.sh
    ./setup.sh
    source .venv/bin/activate
    cp .env.example .env

Edit .env and insert replacement credentials.

Never commit the populated .env file.

## Models

    magnus models

The catalog is in config/models.yaml. Every entry marked verified was
checked against the Hugging Face API: the repository exists and the file
sizes in the notes come from the API itself.

Backends:

- `abliteration.ai` models run through https://api.abliteration.ai/v1
  (OpenAI-compatible, tool calling supported). Model IDs:
  `abliterated-model-large-flash`, `abliterated-model`,
  `abliterated-model-large-v2`, and the deprecated `abliterated-model-large`.
- GGUF entries expect an OpenAI-compatible server (llama.cpp, LM Studio,
  llamafile) on 127.0.0.1:8080.
- The safetensors repos (Qwen-3.8-27B, GLM-4.7-Flash-heretic, the two
  DeepSeek V4.1 FP8 builds) are not deployed on any HF Inference Provider,
  so they cannot be called through the HF router; download and serve them
  locally with vLLM or llama.cpp instead.

## Download models

Preview the plan:

    python download_models.py

Execute the download:

    python download_models.py --execute

The default selection is approximately 112 GB (GLM-5.3-Flash IQ1_S +
Qwen-3.8 8-bit MLX + Qwen3 4B Q8_0). The script refuses a smaller
selection unless --allow-under-100 is supplied, and refuses to download
into a disk that cannot hold it.

Download only one configured model:

    python download_models.py --only glm53-flash-uncensored-iq1s --execute

Use a different file pattern:

    python download_models.py --only qwen3-space-agent-4b --pattern "*.gguf" --execute

## CLI

Run one task:

    magnus run "Inspect this workspace and create a tested Python project"

Open an interactive session:

    magnus chat

Build the sandbox:

    magnus sandbox-build

## Web UI

    magnus serve --host 127.0.0.1 --port 8765

Open http://127.0.0.1:8765 in a browser for the full agent workbench,
modeled on Claude, Kilo Code, and Manus:

- Chat with server-sent-event streaming of every agent step
- Kilo-style modes: Architect (plan-only), Code, Debug, and Ask; the
  mode swaps the system prompt and restricts the tool set (planning and
  ask modes are read-only)
- Manus-style right panel: Plan checklist, Activity timeline with
  expandable tool calls and results, and a Files tab that previews any
  workspace artifact
- Claude-style session sidebar with model picker from the verified
  catalog in config/models.yaml
- Kilo-style checkpoints: snapshot the workspace at any time and roll
  back from the Checkpoints tab

The REST API remains available under /api:

## REST API

    magnus serve --host 127.0.0.1 --port 8765

Request:

    curl http://127.0.0.1:8765/chat \
      -H "Content-Type: application/json" \
      -d '{"prompt":"Create a README.md","max_steps":20}'

## MCP server for IDE clients

    magnus mcp-serve

Example client configuration:

    {
      "mcpServers": {
        "magnus": {
          "command": "/absolute/path/magnus-agent/.venv/bin/magnus",
          "args": [
            "mcp-serve",
            "--workspace",
            "/absolute/path/magnus-agent/workspace"
          ]
        }
      }
    }

Configure additional MCP client servers in config/mcp.json.

## Local model serving

The local GGUF and MLX entries expect an OpenAI-compatible server on
127.0.0.1:8080.

Example llama.cpp invocation (mainline b11279 or newer for GLM-5.3-Flash):

    llama-server \
      -m models/glm53-flash-uncensored-iq1s/GLM-5.3-Flash-Uncensored-IQ1S-00001-of-00002.gguf \
      --mmproj models/glm53-flash-uncensored-iq1s/mmproj-GLM-5.3-Flash-F16.gguf \
      --host 127.0.0.1 \
      --port 8080 \
      -c 16384 \
      --jinja \
      --reasoning-budget 1024

Point at the first shard; llama.cpp loads the rest automatically. The
upstream card measured the model with a 1024-token reasoning budget for
code and chat; drop the flag for hard math.

## Heretic

The heretic tool executes on the host because model ablation normally
requires access to model weights and possibly GPU memory.

Verify the installed version:

    heretic --help

The agent passes arguments as an argv array to avoid shell quoting
issues.

## Sandbox security

The sandbox:

- Is not privileged
- Drops Linux capabilities
- Uses no-new-privileges
- Has a PID limit
- Has configurable memory and CPU limits
- Uses no network by default
- Receives only the agent workspace
- Does not receive the Docker socket

The host-side browser, web, model, and heretic tools are separate from
the container sandbox.
