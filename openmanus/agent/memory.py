"""Conversation memory with simple context-window trimming."""
from __future__ import annotations

from openmanus.models.base import Message


class ConversationMemory:
    def __init__(self, max_messages: int = 120) -> None:
        self.max_messages = max_messages
        self.messages: list[Message] = []

    def add(self, message: Message) -> None:
        self.messages.append(message)
        if len(self.messages) > self.max_messages:
            system = [m for m in self.messages if m.role == "system"][:1]
            rest = [m for m in self.messages if m.role != "system"]
            self.messages = system + rest[-(self.max_messages - len(system)) :]

    def as_history(self) -> list[Message]:
        return list(self.messages)
