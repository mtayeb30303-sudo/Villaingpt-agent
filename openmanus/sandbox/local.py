"""Local subprocess sandbox: workspace-rooted, per-command timeout.

This is the default. It is *not* OS-level isolation; for stronger isolation
use DockerSandbox (`--sandbox docker`).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from openmanus.sandbox.base import BaseSandbox, ExecResult


class LocalSandbox(BaseSandbox):
    name = "local"

    def __init__(self, root: str | Path = "workspace") -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, cwd: str) -> Path:
        p = (self.root / cwd).resolve() if cwd else self.root
        if not str(p).startswith(str(self.root)):
            p = self.root
        return p

    def run(self, command: str, cwd: str = "", timeout: float = 120.0) -> ExecResult:
        workdir = self._resolve(cwd)
        try:
            proc = subprocess.run(
                ["bash", "-c", command],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return ExecResult(proc.stdout, proc.stderr, proc.returncode)
        except subprocess.TimeoutExpired as exc:
            return ExecResult(
                (exc.stdout or "") if isinstance(exc.stdout, str) else "",
                (exc.stderr or "") if isinstance(exc.stderr, str) else "",
                -1,
                timed_out=True,
            )

    def write_file(self, path: str, content: str) -> None:
        target = self._resolve(str(Path(path).parent))
        target.mkdir(parents=True, exist_ok=True)
        (self._resolve("") / path).write_text(content, encoding="utf-8")

    def read_file(self, path: str) -> str:
        return (self._resolve("") / path).read_text(encoding="utf-8")
