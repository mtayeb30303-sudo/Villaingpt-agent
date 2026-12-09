"""Deployable web IDE + HTTP API for the OpenManus / VillainGPT agent.

Listens on $PORT (default 8000) and is safe to run behind a host:
  GET  /                    single-page IDE (no build step)
  GET  /api/health          keys, storage, workspace, tools, sandbox
  GET  /api/models          model catalog + credential readiness
  POST /api/models/verify   live HuggingFace Hub / provider check
  GET  /api/tools           tool schemas exposed to the agent
  GET  /api/files           workspace file listing
  GET  /api/file            read one file
  PUT  /api/file            write one file
  POST /api/terminal        run a command in the sandbox
  POST /api/run             run the agent, JSON result
  POST /api/run/stream      run the agent, Server-Sent-Events stream
  DELETE /api/session/{id}  clear conversation history for a session

Secrets are only ever read from the environment (HF_TOKEN, ABLITERATION_API_KEY,
OPENROUTER_API_KEY, LOCAL_BASE_URL) and are never returned to clients.
"""
from __future__ import annotations

import hmac
import json
import os
import queue
import threading
from base64 import b64decode
from pathlib import Path
from typing import Any, Callable

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse

from openmanus.agent.loop import Agent, RunResult
from openmanus.config import STORAGE, abliteration_key, hf_token, openrouter_key
from openmanus.models import MODELS, ModelSpec, get as get_spec
from openmanus.models.base import BaseChatModel, Message
from openmanus.models.openai_compat import OpenAICompatModel
from openmanus.models.verify import verify_provider, verify_repo
from openmanus.sandbox.local import LocalSandbox
from openmanus.tools.registry import default_registry

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_STEPS = int(os.environ.get("OPENMANUS_MAX_STEPS", "30"))
MAX_FILE_BYTES = 400_000
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", ".mypy_cache", "models_cache"}

# Injectable for tests; production resolves a real client from env credentials.
MODEL_FACTORY: Callable[[str], BaseChatModel] | None = None
SESSIONS: dict[str, list[Message]] = {}
RUN_LOCK = threading.Lock()

app = FastAPI(
    title="VillainGPT Agent IDE",
    version="0.2.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)


# --------------------------------------------------------------------------- paths
def workspace_root() -> Path:
    root = Path(os.environ.get("OPENMANUS_WORKSPACE", "workspace")).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def safe_path(rel: str) -> Path:
    root = workspace_root()
    target = (root / (rel or ".")).resolve()
    if target != root and not str(target).startswith(str(root) + os.sep):
        raise HTTPException(status_code=400, detail="path escapes the workspace")
    return target


# --------------------------------------------------------------------------- models
def providers() -> dict[str, bool]:
    return {
        "abliteration": bool(abliteration_key()),
        "huggingface": bool(hf_token()),
        "openrouter": bool(openrouter_key()),
        "local": bool(os.environ.get("LOCAL_BASE_URL", "").strip()),
    }


def _local_base_url() -> str:
    return os.environ.get("LOCAL_BASE_URL", "").strip().rstrip("/")


def resolve_model(selection: str) -> BaseChatModel:
    """Map a UI/CLI selection string to a chat model client."""
    if MODEL_FACTORY is not None:
        return MODEL_FACTORY(selection)
    sel = (selection or "").strip()
    local_url = _local_base_url()

    if not sel or sel == "auto":
        if abliteration_key():
            return OpenAICompatModel.abliteration("abliterated-model-large-flash")
        if local_url:
            return OpenAICompatModel(
                os.environ.get("LOCAL_MODEL", "local"), local_url,
                os.environ.get("LOCAL_API_KEY", "local"),
            )
        if hf_token() and os.environ.get("HF_DEFAULT_MODEL"):
            return OpenAICompatModel.hf_router(os.environ["HF_DEFAULT_MODEL"])
        if openrouter_key() and os.environ.get("OPENROUTER_DEFAULT_MODEL"):
            return OpenAICompatModel(
                os.environ["OPENROUTER_DEFAULT_MODEL"],
                "https://openrouter.ai/api/v1", openrouter_key(),
            )
        raise RuntimeError(
            "No model credentials configured. Add ABLITERATION_API_KEY or HF_TOKEN in "
            "Settings -> Environment variables, or point LOCAL_BASE_URL at an "
            "OpenAI-compatible server (vLLM / llama.cpp)."
        )

    if sel.startswith("abliteration:"):
        return OpenAICompatModel.abliteration(sel.split(":", 1)[1])
    if sel.startswith("hf:"):
        return OpenAICompatModel.hf_router(sel.split(":", 1)[1])
    if sel.startswith("openrouter:"):
        key = openrouter_key()
        if not key:
            raise RuntimeError("Set OPENROUTER_API_KEY to use openrouter: models")
        return OpenAICompatModel(sel.split(":", 1)[1], "https://openrouter.ai/api/v1", key)
    if sel.startswith("local:"):
        if not local_url:
            raise RuntimeError(
                "Set LOCAL_BASE_URL (for example http://127.0.0.1:8080/v1) to use local: models"
            )
        return OpenAICompatModel(
            sel.split(":", 1)[1], local_url, os.environ.get("LOCAL_API_KEY", "local")
        )

    spec = get_spec(sel)
    if spec.kind == "abliteration-api":
        return OpenAICompatModel.abliteration(spec.repo)
    if spec.kind in ("hf-router", "hf-local"):
        return OpenAICompatModel.hf_router(spec.repo)
    raise RuntimeError(
        f"{spec.name} is a downloadable {spec.kind} checkpoint, not a hosted endpoint. "
        f"Serve it locally (llama.cpp / vLLM) and set LOCAL_BASE_URL + LOCAL_MODEL, "
        f"then select local:{spec.repo}."
    )


def selection_for(spec: ModelSpec) -> str:
    if spec.kind == "abliteration-api":
        return f"abliteration:{spec.repo}"
    if spec.kind in ("hf-router", "hf-local"):
        return f"hf:{spec.repo}"
    return f"local:{spec.repo}"


def model_payload(spec: ModelSpec, prov: dict[str, bool]) -> dict[str, Any]:
    if spec.kind == "abliteration-api":
        ready = prov["abliteration"]
    elif spec.kind in ("hf-router", "hf-local"):
        ready = prov["huggingface"]
    else:
        ready = prov["local"]
    download = ""
    if "download" in spec.tags:
        download = f"huggingface-cli download {spec.repo} --local-dir models_cache/{spec.name}"
    return {
        "name": spec.name,
        "kind": spec.kind,
        "repo": spec.repo,
        "gguf_file": spec.gguf_file,
        "est_size_gb": spec.est_size_gb,
        "notes": spec.notes,
        "tags": list(spec.tags),
        "ready": ready,
        "selection": selection_for(spec),
        "download_command": download,
    }


# --------------------------------------------------------------------------- agent run
def run_objective(
    objective: str,
    selection: str,
    session_id: str,
    on_event: Callable[[str, str], None],
    max_steps: int | None = None,
) -> tuple[RunResult, str]:
    model = resolve_model(selection)
    registry, tracker = default_registry(root=str(workspace_root()))
    history = list(SESSIONS.get(session_id, []))[-40:]
    agent = Agent(
        model, registry, tracker,
        max_steps=max_steps or MAX_STEPS,
        on_event=on_event,
    )
    result = agent.run(objective, history=history)
    hist = SESSIONS.setdefault(session_id, [])
    hist.append(Message(role="user", content=objective))
    hist.append(Message(role="assistant", content=result.final_answer))
    del hist[:-40]
    return result, tracker.render()


# --------------------------------------------------------------------------- auth
@app.middleware("http")
async def basic_auth(request: Request, call_next):
    password = os.environ.get("OPENMANUS_PASSWORD", "")
    if password and request.url.path not in ("/api/health",):
        header = request.headers.get("authorization", "")
        supplied = ""
        if header.startswith("Basic "):
            try:
                supplied = b64decode(header[6:]).decode("utf-8").split(":", 1)[-1]
            except Exception:
                supplied = ""
        elif header.startswith("Bearer "):
            supplied = header[7:]
        if not supplied or not hmac.compare_digest(supplied, password):
            return PlainTextResponse(
                "authentication required",
                status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="VillainGPT Agent IDE"'},
            )
    return await call_next(request)


# --------------------------------------------------------------------------- routes
@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    page = STATIC_DIR / "index.html"
    if not page.exists():
        return HTMLResponse("<h1>VillainGPT Agent IDE</h1><p>static/index.html missing</p>", status_code=500)
    return HTMLResponse(page.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    registry, _ = default_registry(root=str(workspace_root()))
    try:
        free_gb = round(STORAGE.free_gb(), 1)
    except OSError:
        free_gb = -1.0
    return {
        "ok": True,
        "version": app.version,
        "workspace": str(workspace_root()),
        "sandbox": os.environ.get("OPENMANUS_SANDBOX", "local"),
        "providers": providers(),
        "storage": {
            "free_gb": free_gb,
            "min_free_gb": STORAGE.min_free_gb,
            "cache_root": str(STORAGE.root),
            "meets_policy": free_gb >= STORAGE.min_free_gb,
        },
        "tools": registry.names(),
        "models": len(MODELS),
        "max_steps": MAX_STEPS,
        "password_protected": bool(os.environ.get("OPENMANUS_PASSWORD")),
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    prov = providers()
    return {
        "providers": prov,
        "models": [model_payload(spec, prov) for spec in MODELS],
    }


@app.post("/api/models/verify")
def verify_models(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    name = str(payload.get("name", "")).strip()
    if name:
        specs = [get_spec(name)]
    else:
        specs = [s for s in MODELS if "/" in s.repo]
    results = []
    for spec in specs:
        row = verify_repo(spec.repo)
        row["name"] = spec.name
        row["kind"] = spec.kind
        results.append(row)
    return {"results": results}


@app.get("/api/providers/verify")
def verify_providers() -> dict[str, Any]:
    out = []
    for kind in ("abliteration", "huggingface"):
        out.append(verify_provider(kind))
    return {"results": out}


@app.get("/api/tools")
def list_tools() -> dict[str, Any]:
    registry, _ = default_registry(root=str(workspace_root()))
    return {
        "tools": [
            {
                "name": schema["function"]["name"],
                "description": schema["function"]["description"],
                "parameters": schema["function"]["parameters"],
            }
            for schema in registry.schemas()
        ]
    }


@app.get("/api/files")
def list_files(path: str = ".") -> dict[str, Any]:
    root = workspace_root()
    base = safe_path(path)
    if not base.exists():
        raise HTTPException(status_code=404, detail=f"{path} does not exist")
    files: list[dict[str, Any]] = []
    if base.is_file():
        files.append({"path": str(base.relative_to(root)), "size": base.stat().st_size})
    else:
        for p in sorted(base.rglob("*")):
            rel = p.relative_to(root)
            if any(part in SKIP_DIRS or part.startswith(".") for part in rel.parts):
                continue
            if p.is_file():
                try:
                    files.append({"path": str(rel), "size": p.stat().st_size})
                except OSError:
                    continue
            if len(files) >= 500:
                break
    return {"root": str(root), "files": files, "count": len(files)}


@app.get("/api/file")
def read_file(path: str) -> dict[str, Any]:
    target = safe_path(path)
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"{path} is not a file")
    data = target.read_bytes()
    if b"\x00" in data[:2048]:
        raise HTTPException(status_code=415, detail="binary file, not shown in the editor")
    text = data.decode("utf-8", "replace")
    return {
        "path": path,
        "content": text[:MAX_FILE_BYTES],
        "truncated": len(text) > MAX_FILE_BYTES,
        "size": len(data),
    }


@app.put("/api/file")
def write_file(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    path = str(payload.get("path", "")).strip()
    if not path:
        raise HTTPException(status_code=400, detail="path is required")
    content = str(payload.get("content", ""))
    target = safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"ok": True, "path": path, "bytes": len(content.encode())}


@app.post("/api/terminal")
def terminal(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    command = str(payload.get("command", "")).strip()
    if not command:
        raise HTTPException(status_code=400, detail="command is required")
    try:
        timeout = min(float(payload.get("timeout", 60) or 60), 120.0)
    except (TypeError, ValueError):
        timeout = 60.0
    sandbox = LocalSandbox(root=workspace_root())
    result = sandbox.run(command, timeout=timeout)
    return {
        "stdout": result.stdout[-20_000:],
        "stderr": result.stderr[-8_000:],
        "exit_code": result.exit_code,
        "timed_out": result.timed_out,
    }


@app.post("/api/run")
def run(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    objective = str(payload.get("objective", "")).strip()[:20_000]
    if not objective:
        raise HTTPException(status_code=400, detail="objective is required")
    selection = str(payload.get("model", "auto"))
    session_id = str(payload.get("session", "default"))[:64]
    events: list[dict[str, str]] = []

    if not RUN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="agent busy with another objective")
    try:
        result, plan = run_objective(
            objective, selection, session_id,
            lambda kind, text: events.append({"kind": kind, "text": text}),
        )
    except RuntimeError as exc:
        return JSONResponse(
            {"events": events + [{"kind": "error", "text": str(exc)}],
             "answer": "", "plan": "", "truncated": True},
            status_code=200,
        )
    finally:
        RUN_LOCK.release()
    return {"events": events, "answer": result.final_answer, "plan": plan,
            "truncated": result.truncated}


@app.post("/api/run/stream")
def run_stream(payload: dict[str, Any] = Body(...)) -> StreamingResponse:
    objective = str(payload.get("objective", "")).strip()[:20_000]
    if not objective:
        raise HTTPException(status_code=400, detail="objective is required")
    selection = str(payload.get("model", "auto"))
    session_id = str(payload.get("session", "default"))[:64]
    q: queue.Queue[dict[str, str]] = queue.Queue()

    def worker() -> None:
        if not RUN_LOCK.acquire(blocking=False):
            q.put({"kind": "error", "text": "agent busy: wait for the current run to finish"})
            q.put({"kind": "done", "text": json.dumps({"answer": "", "plan": "", "truncated": True})})
            return
        try:
            result, plan = run_objective(
                objective, selection, session_id,
                lambda kind, text: q.put({"kind": kind, "text": text}),
            )
            q.put({"kind": "done", "text": json.dumps(
                {"answer": result.final_answer, "plan": plan, "truncated": result.truncated}
            )})
        except Exception as exc:  # surfaced to the UI, never swallowed
            q.put({"kind": "error", "text": f"{type(exc).__name__}: {exc}"})
            q.put({"kind": "done", "text": json.dumps({"answer": "", "plan": "", "truncated": True})})
        finally:
            RUN_LOCK.release()

    threading.Thread(target=worker, daemon=True).start()

    def stream():
        while True:
            item = q.get()
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            if item["kind"] == "done":
                return

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.delete("/api/session/{session_id}")
def clear_session(session_id: str) -> dict[str, Any]:
    SESSIONS.pop(session_id, None)
    return {"ok": True, "session": session_id}


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
