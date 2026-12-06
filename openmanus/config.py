"""Configuration loaded from environment variables. Never hardcode secrets."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path | None = None) -> None:
    p = path or Path(".env")
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def hf_token() -> str:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""


def abliteration_key() -> str:
    return os.environ.get("ABLITERATION_API_KEY") or ""


def openrouter_key() -> str:
    return os.environ.get("OPENROUTER_API_KEY") or ""


ABLITERATION_BASE_URL = "https://api.abliteration.ai/v1"
HF_ROUTER_BASE_URL = "https://router.huggingface.co/v1"


@dataclass
class StorageConfig:
    """Disk budget for downloaded model weights."""

    root: Path = field(default_factory=lambda: Path(os.environ.get("OPENMANUS_MODEL_CACHE", "models_cache")))
    min_free_gb: float = float(os.environ.get("OPENMANUS_MIN_DISK_GB", "100"))

    def free_gb(self) -> float:
        usage = shutil.disk_usage(self.root if self.root.exists() else Path.cwd())
        return usage.free / 1024**3

    def ensure_budget(self, needed_gb: float) -> None:
        free = self.free_gb()
        if free < self.min_free_gb:
            raise RuntimeError(
                f"Only {free:.1f} GB free, policy requires at least {self.min_free_gb:.0f} GB free"
            )
        if needed_gb > free:
            raise RuntimeError(f"Model needs {needed_gb:.0f} GB but only {free:.1f} GB free")

    def meets_minimum(self) -> bool:
        return self.free_gb() >= self.min_free_gb


STORAGE = StorageConfig()
