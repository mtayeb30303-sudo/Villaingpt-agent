import json

from openmanus.agent.loop import Agent, RunResult, parse_tool_calls
from openmanus.models.base import Message
from openmanus.tools.planning import TaskTracker
from openmanus.tools.registry import default_registry


class FakeModel:
    """Emits a scripted sequence of tool calls, then a final answer."""

    name = "fake"

    def __init__(self, script):
        self.script = list(script)
        self.received_tools = None

    def chat(self, messages, tools=None):
        self.received_tools = tools
        return self.script.pop(0) if self.script else Message(role="assistant", content="done")


def test_registry_has_default_tools():
    reg, tracker = default_registry(root="/tmp/om-test-ws")
    assert set(reg.names()) == {
        "bash", "read_file", "write_file", "edit_file", "list_dir",
        "python_repl", "web_fetch", "web_search", "plan",
    }
    assert len(reg.schemas()) == 9


def test_registry_executes_bash_and_files():
    reg, _ = default_registry(root="/tmp/om-test-ws2")
    out = reg.execute("write_file", {"path": "a.txt", "content": "hello"})
    assert "wrote" in out
    assert "hello" in reg.execute("read_file", {"path": "a.txt"})
    assert reg.execute("bash", {"command": "cat a.txt"}).strip().endswith("hello")


def test_edit_file_requires_unique_match():
    reg, _ = default_registry(root="/tmp/om-test-ws3")
    reg.execute("write_file", {"path": "b.txt", "content": "x x x"})
    out = reg.execute("edit_file", {"path": "b.txt", "old_text": "x", "new_text": "y"})
    assert "error" in out
    assert reg.execute("read_file", {"path": "b.txt"}) == "    1  x x x"


def test_unknown_tool_and_bad_args_return_error_string():
    reg, _ = default_registry(root="/tmp/om-test-ws4")
    assert "unknown tool" in reg.execute("nope", {})
    assert "tool error" in reg.execute("bash", "{bad json")
    assert "exit_code=3" in reg.execute("bash", {"command": "exit 3"})


def test_parse_tool_calls_native_and_json_fallback():
    native = Message(role="assistant", content="", tool_calls=[
        {"id": "1", "function": {"name": "bash", "arguments": json.dumps({"command": "ls"})}}
    ])
    calls = parse_tool_calls(native)
    assert calls == [("bash", {"command": "ls"})]

    fallback = Message(role="assistant", content='{"tool": "plan", "arguments": {"tasks": []}}')
    assert parse_tool_calls(fallback) == [("plan", {"tasks": []})]


def test_agent_loop_runs_tools_until_final_answer():
    reg, tracker = default_registry(root="/tmp/om-test-ws5")
    model = FakeModel([
        Message(role="assistant", content="", tool_calls=[
            {"id": "t1", "function": {"name": "write_file",
             "arguments": json.dumps({"path": "out.txt", "content": "made by agent"})}},
        ]),
        Message(role="assistant", content="All done."),
    ])
    agent = Agent(model, reg, tracker, max_steps=5)
    result = agent.run("create out.txt")
    assert isinstance(result, RunResult)
    assert not result.truncated
    assert result.final_answer == "All done."
    assert result.steps[0].tool_name == "write_file"
    assert reg.get("read_file").run(path="out.txt") == "    1  made by agent"


def test_agent_respects_step_budget():
    reg, tracker = default_registry(root="/tmp/om-test-ws6")
    echo = Message(role="assistant", content="", tool_calls=[
        {"id": "t", "function": {"name": "bash", "arguments": json.dumps({"command": "true"})}}
    ])
    agent = Agent(FakeModel([echo] * 3), reg, tracker, max_steps=2)
    result = agent.run("loop forever")
    assert result.truncated
    assert len(result.steps) == 2
