"""Live availability checks for HuggingFace repos and hosted providers.

Nothing here is cached or invented: every field comes from a real HTTP response,
so the UI can show what actually exists instead of assuming.
"""
from __future__ import annotations

from typing import Any

import httpx

from openmanus.config import HF_ROUTER_BASE_URL, abliteration_key, hf_token

HF_API = "https://huggingface.co/api/models"


def _headers() -> dict[str, str]:
    token = hf_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


def verify_repo(repo: str, timeout: float = 20.0) -> dict[str, Any]:
    """Check one HF repo: does it exist, is it gated, which providers serve it."""
    if not repo or "/" not in repo:
        return {"repo": repo, "status": "not_a_repo_id", "exists": False, "providers": []}
    try:
        resp = httpx.get(f"{HF_API}/{repo}", headers=_headers(), timeout=timeout)
    except httpx.HTTPError as exc:
        return {
            "repo": repo,
            "status": "unreachable",
            "exists": False,
            "providers": [],
            "error": f"{type(exc).__name__}: {exc}",
        }

    if resp.status_code == 404:
        return {"repo": repo, "status": "not_found", "exists": False, "providers": [],
                "error": "repository not found"}
    if resp.status_code in (401, 403):
        return {"repo": repo, "status": "unauthorized", "exists": False, "providers": [],
                "error": "gated or private repo; a valid HF_TOKEN is required"}
    if resp.status_code != 200:
        return {"repo": repo, "status": f"http_{resp.status_code}", "exists": False,
                "providers": [], "error": resp.text[:200]}

    try:
        data = resp.json()
    except ValueError:
        return {"repo": repo, "status": "bad_response", "exists": False, "providers": []}

    providers = sorted(
        {
            str(p.get("provider"))
            for p in (data.get("inferenceProviderMapping") or [])
            if p.get("provider")
        }
    )
    siblings = [str(s.get("rfilename", "")) for s in (data.get("siblings") or [])]
    gguf = [f for f in siblings if f.endswith(".gguf")]
    return {
        "repo": repo,
        "status": "ok",
        "exists": True,
        "providers": providers,
        "serverless": bool(providers),
        "gated": bool(data.get("gated")),
        "downloads": data.get("downloads", 0),
        "likes": data.get("likes", 0),
        "pipeline_tag": data.get("pipeline_tag", ""),
        "gguf_files": gguf[:12],
        "files": len(siblings),
    }


def verify_provider(kind: str, timeout: float = 15.0) -> dict[str, Any]:
    """Check a hosted provider with the configured key (never echoes the key)."""
    if kind == "abliteration":
        key = abliteration_key()
        if not key:
            return {"provider": "abliteration", "status": "missing_key", "ok": False}
        url, headers = "https://api.abliteration.ai/v1/models", {"Authorization": f"Bearer {key}"}
    elif kind == "huggingface":
        token = hf_token()
        if not token:
            return {"provider": "huggingface", "status": "missing_key", "ok": False}
        url, headers = f"{HF_ROUTER_BASE_URL}/models", {"Authorization": f"Bearer {token}"}
    else:
        return {"provider": kind, "status": "unsupported", "ok": False}

    try:
        resp = httpx.get(url, headers=headers, timeout=timeout)
    except httpx.HTTPError as exc:
        return {"provider": kind, "status": "unreachable", "ok": False,
                "error": f"{type(exc).__name__}: {exc}"}

    if resp.status_code != 200:
        return {"provider": kind, "status": f"http_{resp.status_code}", "ok": False,
                "error": resp.text[:200]}

    models: list[str] = []
    try:
        body = resp.json()
        rows = body.get("data") if isinstance(body, dict) else body
        for row in rows or []:
            if isinstance(row, dict) and row.get("id"):
                models.append(str(row["id"]))
    except ValueError:
        pass
    return {"provider": kind, "status": "ok", "ok": True, "models": models[:200], "count": len(models)}
