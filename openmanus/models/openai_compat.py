"""Client for any OpenAI-compatible /chat/completions endpoint.

Covers:
  - Abliteration.ai hosted API (api.abliteration.ai/v1, key from ABLITERATION_API_KEY)
  - HuggingFace Inference router (router.huggingface.co/v1, key from HF_TOKEN)
  - Any OpenAI-compatible base URL the user points at (vLLM, llama.cpp server, OpenRouter...)
"""
from __future__ import annotations

import json
from typing import Any

import httpx

from openmanus.config import HF_ROUTER_BASE_URL, abliteration_key, hf_token
from openmanus.models.base import BaseChatModel, Message


class OpenAICompatModel(BaseChatModel):
    def __init__(
        self,
        model_id: str,
        api_base: str,
        api_key: str,
        name: str = "",
        temperature: float = 0.7,
        timeout: float = 180.0,
    ) -> None:
        self.model_id = model_id
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.name = name or model_id
        self.temperature = temperature
        self.timeout = timeout

    @classmethod
    def abliteration(cls, model_id: str = "abliterated-model-large-flash") -> "OpenAICompatModel":
        key = abliteration_key()
        if not key:
            raise RuntimeError("Set ABLITERATION_API_KEY in your environment (or .env) first")
        return cls(model_id, "https://api.abliteration.ai/v1", key)

    @classmethod
    def hf_router(cls, model_id: str) -> "OpenAICompatModel":
        token = hf_token()
        if not token:
            raise RuntimeError("Set HF_TOKEN in your environment (or .env) first")
        return cls(model_id, HF_ROUTER_BASE_URL, token)

    def chat(self, messages: list[Message], tools: list[dict[str, Any]] | None = None) -> Message:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [m.as_dict() for m in messages],
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
        resp = httpx.post(
            f"{self.api_base}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        raw = choice.get("message", {})
        return Message(
            role=raw.get("role", "assistant"),
            content=raw.get("content") or "",
            tool_calls=raw.get("tool_calls") or [],
        )

    def stream(self, messages: list[Message]) -> str:
        """Plain non-tool streaming completion, returns concatenated text."""
        payload = {
            "model": self.model_id,
            "messages": [m.as_dict() for m in messages],
            "temperature": self.temperature,
            "stream": True,
        }
        chunks: list[str] = []
        with httpx.stream(
            "POST",
            f"{self.api_base}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body.strip() == "[DONE]":
                    break
                try:
                    delta = json.loads(body)["choices"][0].get("delta", {})
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                text = delta.get("content")
                if text:
                    chunks.append(text)
        return "".join(chunks)
