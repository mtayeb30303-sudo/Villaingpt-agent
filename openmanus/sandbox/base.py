"""Sandbox contract for command execution."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def summary(self, limit: int = 8000) -> str:
        text = f"exit_code={self.exit_code}\n"
        if self.timed_out:
            text += "[timed out]\n"
        if self.stdout:
            text += f"stdout:\n{self.stdout[:limit]}\n"
        if self.stderr:
            text += f"stderr:\n{self.stderr[:limit]}\n"
        return text or "(no output)"


class BaseSandbox(ABC):
    name: str = "base"

    @abstractmethod
    def run(self, command: str, cwd: str = "", timeout: float = 120.0) -> ExecResult:
        raise NotImplementedError

    def write_file(self, path: str, content: str) -> None:
        raise NotImplementedError

    def read_file(self, path: str) -> str:
        raise NotImplementedError
