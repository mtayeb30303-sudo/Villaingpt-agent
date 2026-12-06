"""Web tools: fetch a URL and search (DuckDuckGo HTML, no API key needed)."""
from __future__ import annotations

import re
from html import unescape
from typing import Any, ClassVar

import httpx

from openmanus.tools.base import Tool

_UA = "Mozilla/5.0 (compatible; OpenManus/0.1)"
_TEXT_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(html: str, limit: int = 6000) -> str:
    text = _TEXT_RE.sub(" ", html)
    text = _TAG_RE.sub(" ", text)
    text = unescape(re.sub(r"\s+", " ", text))
    return text[:limit]


class WebFetchTool(Tool):
    name = "web_fetch"
    description = "Fetch a URL and return its readable text content (HTML converted to text)."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"url": {"type": "string"}},
        "required": ["url"],
    }

    def run(self, url: str = "", **_: Any) -> str:
        with httpx.Client(follow_redirects=True, timeout=30.0, headers={"User-Agent": _UA}) as client:
            resp = client.get(url)
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "")
            if "html" in ctype:
                return _strip_html(resp.text)
            return resp.text[:6000]


class WebSearchTool(Tool):
    name = "web_search"
    description = "Search the web (DuckDuckGo) and return titles, URLs, and snippets."
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }

    def run(self, query: str = "", **_: Any) -> str:
        with httpx.Client(follow_redirects=True, timeout=30.0, headers={"User-Agent": _UA}) as client:
            resp = client.get("https://html.duckduckgo.com/html/", params={"q": query})
            resp.raise_for_status()
        results = re.findall(
            r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?class="result__snippet"[^>]*>(.*?)</a>',
            resp.text,
            re.S,
        )
        if not results:
            return "no results"
        out = []
        for url, title, snippet in results[:6]:
            title = _strip_html(title, 120)
            snippet = _strip_html(snippet, 220)
            out.append(f"- {title}\n  {url}\n  {snippet}")
        return "\n".join(out)
