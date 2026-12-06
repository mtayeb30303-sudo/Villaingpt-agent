"""Model registry: every candidate model, where it lives, and how to reach it."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str  # "abliteration-api" | "hf-router" | "gguf-local" | "hf-local"
    repo: str = ""  # HF repo id (or API model id)
    gguf_file: str = ""  # specific GGUF file inside the repo, if applicable
    est_size_gb: float = 0.0
    api_base: str = ""
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


ABLITERATION_API_MODELS = (
    "abliterated-model-large-flash",
    "abliterated-model",
    "abliterated-model-large-v2",
    "abliterated-model-large",
)

MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="abliteration-large-flash",
        kind="abliteration-api",
        repo="abliterated-model-large-flash",
        api_base="https://api.abliteration.ai/v1",
        est_size_gb=0,
        notes="Abliteration.ai hosted DeepSeek V4.1-Flash-1017, 1M ctx, vision, tool calling",
        tags=("api", "vision", "tools"),
    ),
    ModelSpec(
        name="abliteration-model",
        kind="abliteration-api",
        repo="abliterated-model",
        api_base="https://api.abliteration.ai/v1",
        notes="Abliteration.ai hosted, 262k ctx, vision, tool calling",
        tags=("api", "vision", "tools"),
    ),
    ModelSpec(
        name="abliteration-large-v2",
        kind="abliteration-api",
        repo="abliterated-model-large-v2",
        api_base="https://api.abliteration.ai/v1",
        notes="Abliteration.ai hosted GLM-5.3, 1M ctx, text only",
        tags=("api", "tools"),
    ),
    ModelSpec(
        name="qwen-3.8-27b-uncensored",
        kind="hf-local",
        repo="junafinity/Qwen-3.8-27B-Uncensored",
        est_size_gb=52,
        notes="bf16 multimodal parent, ~52 GB, transformers AutoModelForImageTextToText",
        tags=("download", "vision", "research"),
    ),
    ModelSpec(
        name="glm-5.3-flash-uncensored-gguf",
        kind="gguf-local",
        repo="BoldingBuilds/GLM-5.3-Flash-Uncensored-GGUF",
        est_size_gb=6,
        notes="GGUF, run with llama.cpp / llama-cpp-python",
        tags=("download", "gguf"),
    ),
    ModelSpec(
        name="glm-5.3-uncensored-fp8",
        kind="hf-local",
        repo="MoonMath-ai/GLM-5.3-Uncensored-FP8",
        est_size_gb=30,
        notes="FP8 quant, vLLM/transformers",
        tags=("download",),
    ),
    ModelSpec(
        name="huihui-glm-5.3-abliterated-gguf",
        kind="gguf-local",
        repo="huihui-ai/Huihui-GLM-5.3-abliterated-GGUF",
        est_size_gb=6,
        notes="GGUF, run with llama.cpp",
        tags=("download", "gguf"),
    ),
    ModelSpec(
        name="huihui-glm-5.3-flash-abliterated-gguf",
        kind="gguf-local",
        repo="huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF",
        est_size_gb=4,
        notes="GGUF, run with llama.cpp",
        tags=("download", "gguf"),
    ),
    ModelSpec(
        name="glm-4.7-flash-heretic",
        kind="hf-router",
        repo="Olafangensan/GLM-4.7-Flash-heretic",
        est_size_gb=60,
        notes="Heretic-decensored GLM-4.7-Flash (30B-A3B MoE); no serverless provider, download or vLLM",
        tags=("download",),
    ),
    ModelSpec(
        name="deepseek-v4.1-flash-1017-uncensored",
        kind="hf-local",
        repo="MoonMath-ai/DeepSeek-V4.1-Flash-1017-uncensored",
        est_size_gb=40,
        notes="Also served hosted via abliteration.ai as abliterated-model-large-flash",
        tags=("download",),
    ),
    ModelSpec(
        name="deepseek-v4.1-flash-uncensored-fp8",
        kind="hf-local",
        repo="dealignai/DeepSeek-V4.1-Flash-UNCENSORED-FP8",
        est_size_gb=20,
        notes="FP8 quant",
        tags=("download",),
    ),
    ModelSpec(
        name="qwen3-space-agent-claude-4b-gguf",
        kind="gguf-local",
        repo="mradermacher/Qwen3-Space.Agent.Claude-Uncensored-4B-GGUF",
        gguf_file="Qwen3-Space.Agent.Claude-Uncensored-4B.Q4_K_M.gguf",
        est_size_gb=3,
        notes="Small 4B GGUF, good default for local llama.cpp on modest hardware",
        tags=("download", "gguf"),
    ),
)


def get(name: str) -> ModelSpec:
    for spec in MODELS:
        if spec.name == name or spec.repo == name:
            return spec
    raise KeyError(
        f"Unknown model {name!r}. Known: {', '.join(s.name for s in MODELS)}"
    )


def table() -> str:
    lines = [f"{'name':40} {'kind':16} {'~GB':>5}  repo"]
    for s in MODELS:
        lines.append(f"{s.name:40} {s.kind:16} {s.est_size_gb:>5.0f}  {s.repo}")
    return "\n".join(lines)
