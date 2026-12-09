# OpenManus

A Manus-style general AI agent: agent loop, tool suite, sandboxed execution, CLI, and a built-in web IDE. Models are served either through hosted OpenAI-compatible APIs (Abliteration.ai, HuggingFace router) or locally (llama.cpp GGUF).

## Run the agent IDE (web, Docker, hosted)

```bash
pip install -r requirements.txt
export HF_TOKEN=hf_...                 # HuggingFace router inference + downloads
export ABLITERATION_API_KEY=ak_...     # abliteration.ai hosted models
export OPENMANUS_PASSWORD=...          # optional: HTTP basic auth for the IDE
python -m openmanus.server             # serves 0.0.0.0:$PORT (default 8000)
```

Docker: `docker build -t villain-agent . && docker run -p 8000:8000 -e HF_TOKEN=... villain-agent`

The single page IDE has four panes:

| Pane | What it does |
| --- | --- |
| Chat log | live `action` / `observation` / `answer` events streamed over SSE while the agent loop runs |
| Model catalog | every registry entry with `ready` state, plus **Verify on HuggingFace**, which queries the Hub and shows whether a repo exists, whether a serverless provider serves it, and how many GGUF files it has |
| Files | browse, open and save files inside the sandbox workspace |
| Terminal | run any shell command inside the workspace through the sandbox |
| Tools | the exact tool schemas handed to the model |

### HTTP API

| Route | Purpose |
| --- | --- |
| `GET /api/health` | version, sandbox kind, tool list, provider/key readiness, disk policy |
| `GET /api/models` | catalog with `selection` strings (`abliteration:`, `hf:`, `local:`) |
| `POST /api/models/verify` | live HuggingFace Hub check for one model or all |
| `GET /api/providers/verify` | live key check against abliteration.ai / HF router |
| `GET /api/tools` | tool schemas |
| `GET /api/files`, `GET|PUT /api/file` | workspace browser and editor |
| `POST /api/terminal` | sandboxed shell command |
| `POST /api/run` | run one objective, returns events + answer + plan |
| `POST /api/run/stream` | same, as a `text/event-stream` |
| `DELETE /api/session/{id}` | drop conversation memory for a session |

### Model kinds and how each is reached

- `abliteration-api` — hosted OpenAI-compatible endpoint (`ABLITERATION_API_KEY`), no download.
- `hf-router` — HuggingFace serverless/Inference-Provider router (`HF_TOKEN`); only works when a provider actually serves that repo, which `verify` reports.
- `hf-local` / `gguf-local` — checkpoints and quants you run yourself: `huggingface-cli download <repo>` then serve with vLLM or llama.cpp and point `LOCAL_BASE_URL` at it (`local:<repo>`). A 1 GB hosted container cannot hold these weights.

### Decensoring models locally (heretic)

`heretic` (p-e-w/heretic) rewrites model weights to remove refusal directions. It needs the model on local disk and a GPU or a long CPU run, so it is a **local/CLI** feature, never run inside the hosted container.

```bash
pip install -e '.[heretic]'          # installs heretic-llm
openmanus check                      # reports whether heretic was found
openmanus heretic ./models/GLM.gguf  # or a hub repo id; extra args pass through
```

The command refuses to start when free disk is below `OPENMANUS_MIN_DISK_GB`, because decensoring writes a full second copy of the weights.

### Storage policy

Downloads are gated by `OPENMANUS_MIN_DISK_GB` (default **100**): the downloader refuses to start when free disk is below the floor, so weights never half-fill a small volume. `GET /api/health` reports current free space and whether the floor is met. Point `OPENMANUS_MODEL_CACHE` at a volume that has that much room; the hosted instance has no persistent disk, so keep multi-gigabyte downloads on your own machine or a mounted volume.

## Install

```bash
cd manus-agent
pip install -e '.[dev]'          # core + tests
pip install -e '.[local-gguf,hf-hub]'  # optional: local GGUF inference + downloads
```

## Keys (never commit them)

```bash
export HF_TOKEN=hf_...                 # HuggingFace: router inference + downloads
export ABLITERATION_API_KEY=ak_...     # Abliteration.ai hosted models
```

Or copy `.env.example` to `.env` and fill it in — `.env` is gitignored and loaded automatically.

## Usage

```bash
openmanus check                                     # verify keys + storage floor
openmanus models list                               # registry + disk budget state
openmanus models show glm-4.7-flash-heretic
openmanus models download qwen3-space-agent-claude-4b-gguf
openmanus chat                                      # interactive agent REPL
openmanus run "write a fizzbuzz.py and test it"     # one objective end-to-end
python -m openmanus.webui                           # web IDE on http://127.0.0.1:7860
```

Model selection:

```bash
openmanus --model abliteration:abliterated-model-large-flash chat   # hosted
openmanus --model hf:zai-org/GLM-4.7-Flash chat                     # HF Inference router
openmanus --base-url http://127.0.0.1:8080/v1 --model local chat    # llama.cpp server
```

## Model registry

| name | kind | ~GB | source |
|---|---|---|---|
| abliteration-large-flash | hosted API | — | api.abliteration.ai `abliterated-model-large-flash` |
| abliteration-model | hosted API | — | api.abliteration.ai `abliterated-model` |
| abliteration-large-v2 | hosted API | — | api.abliteration.ai `abliterated-model-large-v2` (GLM-5.3) |
| qwen-3.8-27b-uncensored | download | 52 | junafinity/Qwen-3.8-27B-Uncensored |
| glm-5.3-flash-uncensored-gguf | download (GGUF) | 6 | BoldingBuilds/GLM-5.3-Flash-Uncensored-GGUF |
| glm-5.3-uncensored-fp8 | download | 30 | MoonMath-ai/GLM-5.3-Uncensored-FP8 |
| huihui-glm-5.3-abliterated-gguf | download (GGUF) | 6 | huihui-ai/Huihui-GLM-5.3-abliterated-GGUF |
| huihui-glm-5.3-flash-abliterated-gguf | download (GGUF) | 4 | huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF |
| glm-4.7-flash-heretic | download | 60 | Olafangensan/GLM-4.7-Flash-heretic |
| deepseek-v4.1-flash-1017-uncensored | download | 40 | MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored |
| deepseek-v4.1-flash-uncensored-fp8 | download | 20 | dealignai/DeepSeek-V4.1-Flash-UNCENSORED-FP8 |
| qwen3-space-agent-claude-4b-gguf | download (GGUF) | 3 | mradermacher/Qwen3-Space.Agent.Claude-Uncensored-4B-GGUF |

The Qwen 3.8 and GLM-4.7/5.3 repos currently have no serverless Inference Provider on the Hub, so they run locally (download + transformers/vLLM/llama.cpp) rather than through the HF router; the DeepSeek V4.1 Flash weights are also served hosted as `abliterated-model-large-flash`, which is the zero-download path.

## Storage policy

Downloads are gated by a 100 GB free-disk floor (`OPENMANUS_MIN_DISK_GB=100`, adjustable). A download is refused if free space drops below the floor or below the model's estimated size. Cache root: `models_cache/` (override with `OPENMANUS_MODEL_CACHE`).

## Architecture

```
openmanus/
  agent/loop.py      think -> act -> observe loop, step budget, JSON tool protocol
  agent/memory.py    conversation memory with window trimming
  agent/prompts.py   system prompt
  tools/             bash, read/write/edit/list files, python_repl, web_search,
                     web_fetch, plan (task tracker); registry dispatch
  sandbox/           local subprocess sandbox (workspace-rooted, timeouts)
                     + Docker sandbox option (--sandbox docker)
  models/            OpenAI-compatible client (Abliteration.ai / HF router /
                     vLLM / llama.cpp server), GGUF runner + download manager,
                     model registry
  cli.py             openmanus CLI (chat / run / models / check)
  webui.py           loopback-only web IDE (chat, plan, tool log)
```

## Sandbox note

The `local` sandbox is workspace-rooted with per-command timeouts but is not OS-level isolation. Use `--sandbox docker` for containerized execution when working with untrusted tasks.

## Tests

```bash
pytest
```

## Responsible use

Uncensored/abliterated checkpoints are configured for research use and ship **without provider guardrails**. You are responsible for the moderation layer, applicable law, and upstream licenses (all listed repos are Apache 2.0 derivatives of their base models).
