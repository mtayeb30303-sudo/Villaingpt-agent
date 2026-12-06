# OpenManus

A Manus-style general AI agent: agent loop, tool suite, sandboxed execution, CLI, and a built-in web IDE. Models are served either through hosted OpenAI-compatible APIs (Abliteration.ai, HuggingFace router) or locally (llama.cpp GGUF).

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
