"""Local model runners.

- GgufLocalModel: runs a GGUF file with llama-cpp-python (optional dependency).
- download_gguf: pulls a GGUF from the HF Hub with a disk-budget check (100 GB floor).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from openmanus.config import STORAGE, hf_token
from openmanus.models.base import BaseChatModel, Message


def _hf_hub():
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub not installed. Run: pip install 'openmanus[hf-hub]'"
        ) from exc
    return hf_hub_download, list_repo_files


def list_gguf_files(repo_id: str) -> list[str]:
    _, list_repo_files = _hf_hub()
    return [f for f in list_repo_files(repo_id, token=hf_token() or None) if f.endswith(".gguf")]


def download_gguf(repo_id: str, filename: str = "", needed_gb: float = 6.0) -> Path:
    """Download one GGUF file into the local cache after checking the disk budget."""
    STORAGE.ensure_budget(needed_gb)
    STORAGE.root.mkdir(parents=True, exist_ok=True)
    hf_hub_download, _ = _hf_hub()
    if not filename:
        files = list_gguf_files(repo_id)
        quants = [f for f in files if "Q4_K_M" in f] or files
        if not quants:
            raise RuntimeError(f"No GGUF files found in {repo_id}")
        filename = quants[0]
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        token=hf_token() or None,
        cache_dir=str(STORAGE.root),
    )
    return Path(path)


class GgufLocalModel(BaseChatModel):
    """Runs a GGUF via llama.cpp. Requires: pip install 'openmanus[local-gguf]'."""

    def __init__(self, gguf_path: str | Path, name: str = "", n_ctx: int = 16384, n_gpu_layers: int = -1) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python not installed. Run: pip install 'openmanus[local-gguf]'"
            ) from exc
        self.path = Path(gguf_path)
        self.name = name or self.path.stem
        self._llm = Llama(
            model=str(self.path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def chat(self, messages: list[Message], tools: list[dict[str, Any]] | None = None) -> Message:
        # Simple text protocol: the loop falls back to JSON-in-text tool calls
        # when the runner has no native tool-calling support.
        prompt = "\n".join(f"{m.role}: {m.content}" for m in messages)
        prompt += "\nassistant:"
        out = self._llm(prompt, max_tokens=2048, stop=["\nuser:"])
        text = out["choices"][0]["text"]
        return Message(role="assistant", content=text)
