"""Python REPL tool executed inside the sandbox."""
from __future__ import annotations

from typing import Any, ClassVar

from openmanus.sandbox.local import LocalSandbox
from openmanus.tools.base import Tool


class PythonReplTool(Tool):
    name = "python_repl"
    description = (
        "Execute a Python script inside the sandbox and return stdout/stderr. "
        "Use for calculations, data inspection, and quick scripts."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
    }

    def __init__(self, sandbox: LocalSandbox) -> None:
        self.sandbox = sandbox

    def run(self, code: str = "", **_: Any) -> str:
        self.sandbox.root.mkdir(parents=True, exist_ok=True)
        script = self.sandbox.root / ".repl_tmp.py"
        script.write_text(code, encoding="utf-8")
        result = self.sandbox.run("python3 .repl_tmp.py", timeout=60.0)
        script.unlink(missing_ok=True)
        return result.summary()
