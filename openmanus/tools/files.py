"""File read/write/edit/list tools, rooted in the sandbox workspace."""
from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from openmanus.sandbox.local import LocalSandbox
from openmanus.tools.base import Tool


def _safe(sandbox: LocalSandbox, path: str) -> Path:
    root = sandbox.root
    target = (root / path).resolve()
    if not str(target).startswith(str(root)):
        raise ValueError(f"path escapes workspace: {path}")
    return target


class ReadFileTool(Tool):
    name = "read_file"
    description = "Read a text file from the workspace. Optionally read a line range."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "offset": {"type": "integer", "description": "0-indexed start line"},
            "limit": {"type": "integer", "description": "max lines to return"},
        },
        "required": ["path"],
    }

    def __init__(self, sandbox: LocalSandbox) -> None:
        self.sandbox = sandbox

    def run(self, path: str = "", offset: int = 0, limit: int = 500, **_: Any) -> str:
        p = _safe(self.sandbox, path)
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        chunk = lines[offset : offset + limit]
        return "\n".join(f"{i + offset + 1:5}  {ln}" for i, ln in enumerate(chunk)) or "(empty)"


class WriteFileTool(Tool):
    name = "write_file"
    description = "Create or overwrite a file in the workspace with the given content."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
    }

    def __init__(self, sandbox: LocalSandbox) -> None:
        self.sandbox = sandbox

    def run(self, path: str = "", content: str = "", **_: Any) -> str:
        p = _safe(self.sandbox, path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} bytes to {path}"


class EditFileTool(Tool):
    name = "edit_file"
    description = "Replace an exact substring in a workspace file. old_text must be unique."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
        },
        "required": ["path", "old_text", "new_text"],
    }

    def __init__(self, sandbox: LocalSandbox) -> None:
        self.sandbox = sandbox

    def run(self, path: str = "", old_text: str = "", new_text: str = "", **_: Any) -> str:
        p = _safe(self.sandbox, path)
        text = p.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count != 1:
            return f"error: old_text found {count} times (need exactly 1); no change made"
        p.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"edited {path}"


class ListDirTool(Tool):
    name = "list_dir"
    description = "List files and directories under a workspace path."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "relative path, default '.'"}},
        "required": [],
    }

    def __init__(self, sandbox: LocalSandbox) -> None:
        self.sandbox = sandbox

    def run(self, path: str = ".", **_: Any) -> str:
        p = _safe(self.sandbox, path)
        if not p.exists():
            return f"error: {path} does not exist"
        entries = sorted(p.iterdir(), key=lambda e: (e.is_file(), e.name))
        return "\n".join(("d " if e.is_dir() else "f ") + e.name for e in entries) or "(empty)"
