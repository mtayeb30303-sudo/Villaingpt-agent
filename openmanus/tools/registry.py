"""Tool registry: builds the default Manus-style toolset and dispatches calls."""
from __future__ import annotations

import json
from typing import Any

from openmanus.sandbox.local import LocalSandbox
from openmanus.sandbox.docker import DockerSandbox
from openmanus.sandbox.base import BaseSandbox
from openmanus.tools.base import Tool
from openmanus.tools.bash import BashTool
from openmanus.tools.files import EditFileTool, ListDirTool, ReadFileTool, WriteFileTool
from openmanus.tools.planning import PlanTool, TaskTracker
from openmanus.tools.python_repl import PythonReplTool
from openmanus.tools.web import WebFetchTool, WebSearchTool


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool {name!r}; available: {', '.join(self._tools)}")
        return self._tools[name]

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any] | str) -> str:
        try:
            tool = self.get(name)
            if isinstance(arguments, str):
                arguments = json.loads(arguments) if arguments.strip() else {}
            return tool.run(**arguments)
        except Exception as exc:
            return f"tool error: {type(exc).__name__}: {exc}"


def default_registry(root: str = "workspace", sandbox: str = "local") -> tuple[ToolRegistry, TaskTracker]:
    sb: BaseSandbox = DockerSandbox(root=root) if sandbox == "docker" else LocalSandbox(root=root)
    tracker = TaskTracker()
    reg = ToolRegistry()
    reg.register(BashTool(sb))
    reg.register(ReadFileTool(sb))
    reg.register(WriteFileTool(sb))
    reg.register(EditFileTool(sb))
    reg.register(ListDirTool(sb))
    reg.register(PythonReplTool(sb))
    reg.register(WebFetchTool())
    reg.register(WebSearchTool())
    reg.register(PlanTool(tracker))
    return reg, tracker
