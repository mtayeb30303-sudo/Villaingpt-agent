from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from agent import MODES, Agent, choose_model, load_models, safe_path

WEB_DIR = Path(__file__).resolve().parent / "web"


def create_app(
    default_model: str = "abliterated-large-flash",
    workspace: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Magnus Agent")
    root = (workspace or Path("./workspace")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    agents: dict[str, Agent] = {}
    locks: dict[str, asyncio.Lock] = {}

    def session_dir(sid: str) -> Path:
        if not sid or any(ch in sid for ch in "/\\."):
            raise HTTPException(status_code=400, detail="Invalid session id")
        return root / "sessions" / sid

    def list_sessions() -> list[dict[str, Any]]:
        sessions = []
        base = root / "sessions"

        if base.is_dir():
            for path in sorted(base.iterdir(), reverse=True):
                if not path.is_dir():
                    continue

                conversation = path / ".magnus" / "conversation.json"
                entry = {
                    "id": path.name,
                    "title": path.name,
                    "updated": int(path.stat().st_mtime),
                    "messages": 0,
                }

                if conversation.exists():
                    try:
                        data = json.loads(
                            conversation.read_text(encoding="utf-8")
                        )
                        entry["messages"] = max(len(data) - 1, 0)
                        first = next(
                            (
                                item
                                for item in data
                                if item.get("role") == "user"
                            ),
                            None,
                        )

                        if first:
                            entry["title"] = str(first.get("content", ""))[:60]
                    except (json.JSONDecodeError, OSError):
                        pass

                sessions.append(entry)

        return sessions

    @app.get("/")
    async def index():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/health")
    async def health():
        return {"status": "ok"}

    @app.get("/api/models")
    async def models():
        return {
            "models": [
                {
                    "id": model["id"],
                    "repo": model.get("repo", ""),
                    "mode": model.get("mode", ""),
                    "verified": bool(model.get("verified")),
                }
                for model in load_models()
            ],
            "default": default_model,
        }

    @app.get("/api/modes")
    async def modes():
        return {
            "modes": [
                {"id": mode_id, "label": mode["label"]}
                for mode_id, mode in MODES.items()
            ],
            "default": "code",
        }

    @app.get("/api/sessions")
    async def sessions():
        return {"sessions": list_sessions()}

    @app.post("/api/sessions")
    async def create_session():
        sid = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        session_dir(sid).mkdir(parents=True, exist_ok=True)
        return {"id": sid}

    @app.delete("/api/sessions/{sid}")
    async def delete_session(sid: str):
        import shutil

        path = session_dir(sid)

        if not path.is_dir():
            raise HTTPException(status_code=404, detail="No such session")

        agents.pop(sid, None)
        shutil.rmtree(path)
        return {"deleted": sid}

    @app.get("/api/sessions/{sid}/messages")
    async def session_messages(sid: str):
        path = session_dir(sid) / ".magnus" / "conversation.json"

        if not path.exists():
            return {"messages": []}

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {"messages": []}

        return {"messages": data}

    @app.get("/api/sessions/{sid}/files")
    async def session_files(sid: str):
        base = session_dir(sid)
        ignored = {".magnus", ".git", "node_modules", "__pycache__", ".venv"}
        files = []

        for path in base.rglob("*"):
            if not path.is_file():
                continue

            if any(part in ignored for part in path.parts):
                continue

            files.append(
                {
                    "path": str(path.relative_to(base)),
                    "bytes": path.stat().st_size,
                }
            )

        files.sort(key=lambda item: item["path"])
        return {"files": files[:2000]}

    @app.get("/api/sessions/{sid}/file")
    async def session_file(sid: str, path: str):
        base = session_dir(sid)

        try:
            target = safe_path(base, path)
        except ValueError:
            raise HTTPException(status_code=400, detail="Path escapes session")

        if not target.is_file():
            raise HTTPException(status_code=404, detail="No such file")

        content = target.read_bytes()[:500_000].decode(
            "utf-8",
            errors="replace",
        )
        return {"path": path, "content": content}

    @app.get("/api/sessions/{sid}/checkpoints")
    async def session_checkpoints(sid: str):
        folder = session_dir(sid) / ".magnus" / "checkpoints"

        if not folder.is_dir():
            return {"checkpoints": []}

        return {
            "checkpoints": sorted(
                item.name for item in folder.iterdir() if item.is_dir()
            )
        }

    @app.post("/api/sessions/{sid}/checkpoint")
    async def session_checkpoint(sid: str, payload: dict):
        agent = agents.get(sid)

        if agent is None:
            raise HTTPException(
                status_code=400,
                detail="No active agent for this session yet",
            )

        label = str(payload.get("label") or time.strftime("%Y%m%d-%H%M%S"))
        return {"path": agent.checkpoint(label)}

    @app.post("/api/sessions/{sid}/rollback")
    async def session_rollback(sid: str, payload: dict):
        agent = agents.get(sid)

        if agent is None:
            raise HTTPException(
                status_code=400,
                detail="No active agent for this session yet",
            )

        label = str(payload.get("label") or "")

        try:
            result = agent.restore(label)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

        return {"result": result}

    @app.post("/api/chat")
    async def chat(payload: dict):
        prompt = str(payload.get("prompt") or "").strip()
        sid = str(payload.get("session") or "")
        requested = str(payload.get("model") or default_model)
        mode = str(payload.get("mode") or "code")
        max_steps = int(payload.get("max_steps", 40))

        if not prompt:
            raise HTTPException(status_code=400, detail="prompt is required")

        if sid:
            base = session_dir(sid)
        else:
            sid = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
            base = root / "sessions" / sid
            base.mkdir(parents=True, exist_ok=True)

        lock = locks.setdefault(sid, asyncio.Lock())

        if lock.locked():
            raise HTTPException(
                status_code=409,
                detail="This session is already running a task",
            )

        try:
            spec = choose_model(requested)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        agent = Agent(
            spec,
            base,
            max_steps=max_steps,
            mode=mode,
        )
        agent.load()
        agents[sid] = agent
        queue: asyncio.Queue = asyncio.Queue()

        async def on_event(event: dict[str, Any]):
            await queue.put(event)

        agent.on_event = on_event

        async def generator():
            yield f"event: start\ndata: {json.dumps({'session': sid, 'model': spec['id'], 'mode': mode})}\n\n"

            async def worker():
                try:
                    async with lock:
                        answer = await agent.run(prompt)
                    await queue.put({"type": "finished", "answer": answer})
                except Exception as exc:
                    await queue.put(
                        {
                            "type": "finished",
                            "answer": f"ERROR: {type(exc).__name__}: {exc}",
                        }
                    )
                finally:
                    await agent.close()
                    await queue.put(None)

            task = asyncio.create_task(worker())

            try:
                while True:
                    event = await queue.get()

                    if event is None:
                        break

                    yield f"event: {event.get('type', 'message')}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
            finally:
                task.cancel()

        return StreamingResponse(
            generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Session-Id": sid,
            },
        )

    return app
