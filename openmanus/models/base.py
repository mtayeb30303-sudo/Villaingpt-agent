"""Model client base class."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    role: str
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_id: str = ""

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        return d


class BaseChatModel(ABC):
    name: str = "base"

    @abstractmethod
    def chat(self, messages: list[Message], tools: list[dict[str, Any]] | None = None) -> Message:
        """One completion step. `tools` is a list of OpenAI-style tool schemas."""
        raise NotImplementedError
