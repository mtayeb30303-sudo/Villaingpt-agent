"""Bash execution tool, routed through the sandbox."""
from __future__ import annotations

from typing import Any, ClassVar

from openmanus.sandbox.base import BaseSandbox
from openmanus.tools.base import Tool


class BashTool(Tool):
    name = "bash"
    description = (
        "Run a bash command inside the sandbox working directory. "
        "Use for CLI work, git, package installs, builds, tests, and file inspection."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The bash command to run"},
            "timeout": {"type": "number", "description": "Timeout in seconds (default 120)"},
        },
        "required": ["command"],
    }

    def __init__(self, sandbox: BaseSandbox) -> None:
        self.sandbox = sandbox

    def run(self, command: str = "", timeout: float = 120.0, **_: Any) -> str:
        return self.sandbox.run(command, timeout=timeout).summary()
