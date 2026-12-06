"""Planning and task-tracking tools (Manus-style TodoList / planning)."""
from __future__ import annotations

from typing import Any, ClassVar

from openmanus.tools.base import Tool


class TaskTracker:
    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []

    def set(self, items: list[dict[str, str]]) -> str:
        self.items = items
        return self.render()

    def render(self) -> str:
        if not self.items:
            return "(no tasks)"
        marks = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]", "failed": "[!]"}
        return "\n".join(
            f"{marks.get(t.get('status', 'pending'), '[ ]')} {t.get('content', '')}"
            for t in self.items
        )


class PlanTool(Tool):
    name = "plan"
    description = (
        "Create or update your task plan for the current objective. "
        "Pass the full list every time; mark one item in_progress when working on it."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "status": {"type": "string", "enum": ["pending", "in_progress", "done", "failed"]},
                    },
                    "required": ["content", "status"],
                },
            }
        },
        "required": ["tasks"],
    }

    def __init__(self, tracker: TaskTracker) -> None:
        self.tracker = tracker

    def run(self, tasks: list[dict[str, str]] | None = None, **_: Any) -> str:
        if not tasks:
            return self.tracker.render()
        return self.tracker.set(tasks)
