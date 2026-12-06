"""The agent loop: think -> act -> observe, with planning and a step budget."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from openmanus.agent.prompts import SYSTEM_PROMPT
from openmanus.models.base import BaseChatModel, Message
from openmanus.tools.registry import ToolRegistry
from openmanus.tools.planning import TaskTracker


@dataclass
class Step:
    thought: str
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""


@dataclass
class RunResult:
    final_answer: str
    steps: list[Step] = field(default_factory=list)
    truncated: bool = False


EventCallback = Callable[[str, str], None]


def parse_tool_calls(message: Message) -> list[tuple[str, dict[str, Any]]]:
    """Normalize tool calls from native OpenAI format or JSON-in-text fallback."""
    calls: list[tuple[str, dict[str, Any]]] = []
    for tc in message.tool_calls:
        fn = tc.get("function", {})
        name = fn.get("name", "")
        raw = fn.get("arguments", "{}")
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except json.JSONDecodeError:
            args = {}
        if name:
            calls.append((name, args))
    if not calls and message.content:
        text = message.content.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        if text.startswith("{") and '"tool"' in text:
            try:
                obj = json.loads(text)
                calls.append((obj["tool"], obj.get("arguments", {}) or {}))
            except (json.JSONDecodeError, KeyError):
                pass
    return calls


class Agent:
    def __init__(
        self,
        model: BaseChatModel,
        registry: ToolRegistry,
        tracker: TaskTracker,
        max_steps: int = 40,
        system_prompt: str = SYSTEM_PROMPT,
        on_event: EventCallback | None = None,
    ) -> None:
        self.model = model
        self.registry = registry
        self.tracker = tracker
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.on_event = on_event or (lambda kind, text: None)

    def _emit(self, kind: str, text: str) -> None:
        self.on_event(kind, text)

    def run(self, objective: str, history: list[Message] | None = None) -> RunResult:
        messages: list[Message] = list(history or [])
        if not messages or messages[0].role != "system":
            messages.insert(0, Message(role="system", content=self.system_prompt))
        messages.append(Message(role="user", content=objective))

        steps: list[Step] = []
        tools = self.registry.schemas()

        for _ in range(self.max_steps):
            try:
                reply = self.model.chat(messages, tools=tools)
            except Exception as exc:
                self._emit("error", f"model call failed: {type(exc).__name__}: {exc}")
                return RunResult(f"model call failed: {exc}", steps, truncated=True)

            calls = parse_tool_calls(reply)
            if not calls:
                self._emit("answer", reply.content)
                steps.append(Step(thought=reply.content, observation="(final answer)"))
                return RunResult(reply.content, steps)

            messages.append(reply)
            for name, args in calls:
                self._emit("action", f"{name} {json.dumps(args, ensure_ascii=False)[:300]}")
                observation = self.registry.execute(name, args)
                self._emit("observation", observation[:500])
                steps.append(Step(thought=reply.content, tool_name=name, tool_args=args, observation=observation))
                messages.append(
                    Message(role="tool", content=observation[:16000], tool_call_id=self._call_id(reply, name))
                )
            plan_state = self.tracker.render()
            if plan_state != "(no tasks)":
                messages.append(Message(role="user", content=f"[current plan]\n{plan_state}"))

        self._emit("error", "step budget exhausted")
        return RunResult("Step budget exhausted before completion.", steps, truncated=True)

    @staticmethod
    def _call_id(reply: Message, name: str) -> str:
        for tc in reply.tool_calls:
            if tc.get("function", {}).get("name") == name:
                return tc.get("id", "")
        return name
