"""Server tests: real HTTP surface of the web IDE with a scripted model client.

These exercise the deployed code path (routing, SSE, workspace sandbox, path
guards, auth) without any network or API key.
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import openmanus.server as server
from openmanus.models.base import BaseChatModel, Message


class ScriptedModel(BaseChatModel):
    """Deterministic stand-in for a hosted model: replays prepared replies."""

    name = "scripted"

    def __init__(self, replies: list[Message]) -> None:
        self.replies = list(replies)

    def chat(self, messages, tools=None) -> Message:
        if self.replies:
            return self.replies.pop(0)
        return Message(role="assistant", content="finished")


def call(name: str, args: dict) -> Message:
    return Message(
        role="assistant",
        content="",
        tool_calls=[{"id": "c1", "type": "function",
                     "function": {"name": name, "arguments": json.dumps(args)}}],
    )


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENMANUS_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.delenv("OPENMANUS_PASSWORD", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    monkeypatch.delenv("ABLITERATION_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LOCAL_BASE_URL", raising=False)
    server.SESSIONS.clear()
    server.MODEL_FACTORY = None
    yield TestClient(server.app)
    server.MODEL_FACTORY = None
    server.SESSIONS.clear()


def test_health_reports_no_credentials_and_toolset(client):
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert body["providers"] == {"abliteration": False, "huggingface": False,
                                "openrouter": False, "local": False}
    assert "bash" in body["tools"] and "write_file" in body["tools"]
    assert body["models"] == 12
    assert body["storage"]["min_free_gb"] == 100.0


def test_ide_page_served(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "VILLAINGPT" in page.text
    assert "Run agent" in page.text


def test_model_catalog_has_selections_for_every_model(client):
    body = client.get("/api/models").json()
    assert len(body["models"]) == 12
    for model in body["models"]:
        assert model["selection"]
        assert model["selection"].split(":", 1)[0] in {"abliteration", "hf", "local"}
        assert model["ready"] is False  # no keys in this environment


def test_agent_run_executes_tool_and_returns_answer(client, tmp_path):
    server.MODEL_FACTORY = lambda selection: ScriptedModel([
        call("write_file", {"path": "notes/hello.txt", "content": "hi from agent"}),
        Message(role="assistant", content="Wrote notes/hello.txt"),
    ])
    resp = client.post("/api/run", json={"objective": "write a note", "session": "t1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Wrote notes/hello.txt"
    kinds = [event["kind"] for event in body["events"]]
    assert "action" in kinds and "observation" in kinds
    assert (tmp_path / "ws" / "notes" / "hello.txt").read_text() == "hi from agent"


def test_agent_run_stream_emits_sse_events(client, tmp_path):
    server.MODEL_FACTORY = lambda selection: ScriptedModel([
        call("list_dir", {"path": "."}),
        Message(role="assistant", content="workspace listed"),
    ])
    with client.stream("POST", "/api/run/stream",
                       json={"objective": "list the workspace", "session": "t2"}) as resp:
        assert resp.status_code == 200
        payloads = [json.loads(line[6:]) for line in resp.iter_lines()
                    if line.startswith("data: ")]
    kinds = [p["kind"] for p in payloads]
    assert kinds[-1] == "done"
    assert "action" in kinds
    done = json.loads(payloads[-1]["text"])
    assert done["answer"] == "workspace listed"


def test_run_without_credentials_reports_configuration_error(client):
    resp = client.post("/api/run", json={"objective": "hello"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == ""
    assert any("ABLITERATION_API_KEY" in e["text"] for e in body["events"] if e["kind"] == "error")


def test_terminal_runs_command_in_workspace(client, tmp_path):
    resp = client.post("/api/terminal", json={"command": "echo hello-sandbox && pwd"})
    body = resp.json()
    assert resp.status_code == 200
    assert "hello-sandbox" in body["stdout"]
    assert str(tmp_path / "ws") in body["stdout"]
    assert body["exit_code"] == 0


def test_file_write_read_and_traversal_guard(client, tmp_path):
    write = client.put("/api/file", json={"path": "src/app.py", "content": "print('x')\n"})
    assert write.status_code == 200
    read = client.get("/api/file", params={"path": "src/app.py"}).json()
    assert read["content"] == "print('x')\n"
    listing = client.get("/api/files").json()
    assert "src/app.py" in [f["path"] for f in listing["files"]]

    escape = client.get("/api/file", params={"path": "../../etc/passwd"})
    assert escape.status_code == 400
    escape_write = client.put("/api/file", json={"path": "../escape.txt", "content": "x"})
    assert escape_write.status_code == 400
    assert not (tmp_path / "escape.txt").exists()


def test_password_protects_ide_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENMANUS_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("OPENMANUS_PASSWORD", "s3cret")
    with TestClient(server.app) as protected:
        assert protected.get("/").status_code == 401
        assert protected.get("/api/health").status_code == 200
        ok = protected.get("/", auth=("agent", "s3cret"))
        assert ok.status_code == 200
        assert protected.get("/", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_tools_endpoint_lists_schemas(client):
    tools = client.get("/api/tools").json()["tools"]
    names = {t["name"] for t in tools}
    assert {"bash", "read_file", "write_file", "edit_file", "list_dir",
            "python_repl", "web_fetch", "web_search", "plan"} <= names
    assert all(t["description"] for t in tools)
