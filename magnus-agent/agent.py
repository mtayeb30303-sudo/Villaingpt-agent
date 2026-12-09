from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import typer
import yaml
from bs4 import BeautifulSoup
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parent
MODELS_FILE = ROOT / "config" / "models.yaml"
MCP_FILE = ROOT / "config" / "mcp.json"
console = Console()

DEFAULT_MODEL = "abliterated-large-flash"

MAX_TOOL_OUTPUT = 100_000


class Termination(Exception):
    pass


def schema(
    name: str,
    description: str,
    properties: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    schema(
        "shell",
        "Run a shell command inside the isolated Docker sandbox.",
        {
            "command": {"type": "string"},
            "timeout": {"type": "integer", "minimum": 1, "maximum": 3600},
        },
        ["command"],
    ),
    schema(
        "python_exec",
        "Execute Python code inside the isolated Docker sandbox.",
        {
            "code": {"type": "string"},
            "timeout": {"type": "integer", "minimum": 1, "maximum": 3600},
        },
        ["code"],
    ),
    schema(
        "read_file",
        "Read a UTF-8 file from the agent workspace.",
        {
            "path": {"type": "string"},
            "max_bytes": {"type": "integer", "minimum": 1, "maximum": 500000},
        },
        ["path"],
    ),
    schema(
        "write_file",
        "Create or overwrite a UTF-8 workspace file.",
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ["path", "content"],
    ),
    schema(
        "edit_file",
        "Replace exact text in a workspace file.",
        {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
            "replace_all": {"type": "boolean"},
        },
        ["path", "old_text", "new_text"],
    ),
    schema(
        "list_files",
        "List files in the workspace.",
        {
            "path": {"type": "string"},
            "max_results": {"type": "integer", "minimum": 1, "maximum": 5000},
        },
    ),
    schema(
        "search_files",
        "Search workspace files with a regular expression.",
        {
            "pattern": {"type": "string"},
            "path": {"type": "string"},
            "max_results": {"type": "integer", "minimum": 1, "maximum": 1000},
        },
        ["pattern"],
    ),
    schema(
        "git_status",
        "Show Git status for the workspace.",
    ),
    schema(
        "git_diff",
        "Show the Git diff for the workspace.",
        {
            "max_bytes": {"type": "integer", "minimum": 1, "maximum": 500000},
        },
    ),
    schema(
        "web_search",
        "Search the public web and return titles and URLs.",
        {
            "query": {"type": "string"},
            "max_results": {"type": "integer", "minimum": 1, "maximum": 20},
        },
        ["query"],
    ),
    schema(
        "web_get",
        "Fetch an HTTP or HTTPS URL.",
        {
            "url": {"type": "string"},
            "max_bytes": {"type": "integer", "minimum": 1, "maximum": 500000},
        },
        ["url"],
    ),
    schema(
        "browser",
        "Control a Chromium browser.",
        {
            "action": {
                "type": "string",
                "enum": [
                    "navigate",
                    "click",
                    "fill",
                    "type",
                    "press",
                    "text",
                    "screenshot",
                    "scroll",
                    "wait_for",
                    "close",
                ],
            },
            "url": {"type": "string"},
            "selector": {"type": "string"},
            "text": {"type": "string"},
            "value": {"type": "string"},
            "direction": {"type": "string", "enum": ["up", "down"]},
        },
        ["action"],
    ),
    schema(
        "update_plan",
        "Create or replace the task plan.",
        {
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "step": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed"],
                        },
                    },
                    "required": ["step", "status"],
                    "additionalProperties": False,
                },
            }
        },
    ),
    schema(
        "memory",
        "Write or read a persistent agent memory note.",
        {
            "action": {"type": "string", "enum": ["write", "read"]},
            "text": {"type": "string"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
        },
        ["action"],
    ),
    schema(
        "ask_user",
        "Ask the interactive operator a question.",
        {"question": {"type": "string"}},
        ["question"],
    ),
    schema(
        "mcp_list",
        "List configured MCP servers and their tools.",
    ),
    schema(
        "mcp_call",
        "Call a tool exposed by an MCP server.",
        {
            "server": {"type": "string"},
            "tool": {"type": "string"},
            "arguments": {"type": "object"},
        },
        ["server", "tool"],
    ),
    schema(
        "delegate",
        "Delegate a bounded subtask to a fresh agent.",
        {
            "task": {"type": "string"},
            "max_steps": {"type": "integer", "minimum": 1, "maximum": 20},
        },
        ["task"],
    ),
    schema(
        "heretic",
        "Run the host heretic command with the supplied argument vector.",
        {
            "argv": {"type": "array", "items": {"type": "string"}},
            "timeout": {"type": "integer", "minimum": 1, "maximum": 86400},
        },
        ["argv"],
    ),
    schema(
        "terminate",
        "Finish the task and return the final answer.",
        {"answer": {"type": "string"}},
        ["answer"],
    ),
]

TOOL_NAMES = {item["function"]["name"] for item in TOOLS}

READ_ONLY_TOOLS = {
    "read_file",
    "list_files",
    "search_files",
    "git_status",
    "git_diff",
    "web_search",
    "web_get",
    "browser",
    "update_plan",
    "memory",
    "ask_user",
    "mcp_list",
    "mcp_call",
    "terminate",
}

MODES: dict[str, dict[str, Any]] = {
    "architect": {
        "label": "Architect / Plan",
        "tools": READ_ONLY_TOOLS,
        "prompt": (
            "MODE: ARCHITECT. Plan before building. Break the request into "
            "a concrete, ordered implementation plan with update_plan, inspect "
            "the existing workspace and web resources for context, and present "
            "the design, tradeoffs, and file-level changes. Do not modify "
            "files; only read, search, and plan."
        ),
    },
    "code": {
        "label": "Code",
        "tools": TOOL_NAMES,
        "prompt": (
            "MODE: CODE. Implement the request end to end. Write and edit "
            "files, run commands in the sandbox, execute tests, and iterate "
            "until the result actually works. Verify before reporting success."
        ),
    },
    "debug": {
        "label": "Debug",
        "tools": TOOL_NAMES,
        "prompt": (
            "MODE: DEBUG. Find root causes, not symptoms. Reproduce the "
            "failure, read the relevant code and logs, form a hypothesis, and "
            "confirm it with a minimal test before fixing. Explain the cause "
            "and the fix."
        ),
    },
    "ask": {
        "label": "Ask",
        "tools": READ_ONLY_TOOLS - {"update_plan"},
        "prompt": (
            "MODE: ASK. Answer questions about the workspace, codebase, or "
            "general topics. Read and search files as needed, cite specific "
            "files and lines, and keep the answer focused. Do not modify files."
        ),
    },
}

DEFAULT_MODE = "code"

DELEGATE_TOOLS = {
    "shell",
    "python_exec",
    "read_file",
    "write_file",
    "edit_file",
    "list_files",
    "search_files",
    "git_status",
    "git_diff",
    "web_search",
    "web_get",
    "update_plan",
    "memory",
    "terminate",
}


def load_models() -> list[dict[str, Any]]:
    raw = yaml.safe_load(MODELS_FILE.read_text(encoding="utf-8"))
    models = []

    for item in raw.get("models", []):
        model = dict(item)

        for key, value in list(model.items()):
            if isinstance(value, str):
                model[key] = os.path.expandvars(value)

        base_url = model.get("base_url", "")

        if base_url_env := model.get("base_url_env"):
            base_url = os.environ.get(base_url_env, "")

        model["base_url"] = base_url
        models.append(model)

    return models


def choose_model(requested: str) -> dict[str, Any]:
    models = load_models()

    if not requested:
        requested = DEFAULT_MODEL

    for model in models:
        if requested in {
            model["id"],
            model["repo"],
            model["model"],
        }:
            return model

    raise typer.BadParameter(f"Unknown model: {requested}")


def safe_path(workspace: Path, requested: str) -> Path:
    root = workspace.resolve()
    candidate = (root / requested).resolve()

    if candidate != root and root not in candidate.parents:
        raise ValueError("Path escapes the workspace")

    return candidate


class Sandbox:
    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.container = None
        self.image = os.environ.get("SANDBOX_IMAGE", "magnus-sandbox:latest")
        self.name = os.environ.get("SANDBOX_NAME", "magnus-sandbox")

    async def ensure(self):
        if self.container is not None:
            return self.container

        try:
            import docker
        except ImportError as exc:
            raise RuntimeError("The docker package is not installed.") from exc

        client = docker.from_env()

        try:
            self.container = client.containers.get(self.name)

            if self.container.status != "running":
                self.container.start()
        except Exception:
            self.container = client.containers.run(
                self.image,
                name=self.name,
                detach=True,
                command=["sleep", "infinity"],
                volumes={
                    str(self.workspace.resolve()): {
                        "bind": "/workspace",
                        "mode": "rw",
                    }
                },
                working_dir="/workspace",
                network_mode=os.environ.get("SANDBOX_NETWORK", "none"),
                mem_limit=os.environ.get("SANDBOX_MEMORY", "8g"),
                nano_cpus=int(
                    float(os.environ.get("SANDBOX_CPUS", "4")) * 1_000_000_000
                ),
                pids_limit=512,
                cap_drop=["ALL"],
                security_opt=["no-new-privileges"],
            )

        return self.container

    async def exec(
        self,
        command: str,
        timeout: int = 120,
        python_code: bool = False,
    ) -> str:
        container = await self.ensure()

        if python_code:
            script = self.workspace / ".magnus" / "execution.py"
            script.parent.mkdir(parents=True, exist_ok=True)
            script.write_text(command, encoding="utf-8")
            inner = "python3 /workspace/.magnus/execution.py"
        else:
            inner = command

        cmd = [
            "bash",
            "-lc",
            f"timeout {int(timeout)}s bash -lc {shlex.quote(inner)}",
        ]

        stdout, stderr = await asyncio.to_thread(
            container.exec_run,
            cmd,
            workdir="/workspace",
            demux=True,
        )

        return json.dumps({
            "stdout": (stdout or b"").decode("utf-8", errors="replace")[-MAX_TOOL_OUTPUT:],
            "stderr": (stderr or b"").decode("utf-8", errors="replace")[-MAX_TOOL_OUTPUT:],
        })


class Browser:
    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.playwright = None
        self.browser = None
        self.page = None

    async def ensure(self):
        if self.page is not None:
            return self.page

        from playwright.async_api import async_playwright

        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(
            headless=True,
            args=["--no-sandbox"],
        )
        self.page = await self.browser.new_page(
            viewport={"width": 1440, "height": 900}
        )

        return self.page

    async def act(self, args: dict[str, Any]) -> str:
        action = args["action"]
        page = await self.ensure()

        if action == "navigate":
            url = args.get("url", "")

            if not url.startswith(("http://", "https://")):
                raise ValueError("Navigation requires an HTTP or HTTPS URL")

            response = await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=30000,
            )

            return json.dumps({
                "url": page.url,
                "status": response.status if response else None,
                "title": await page.title(),
            })

        if action == "click":
            await page.click(args["selector"], timeout=30000)
            return "Clicked."

        if action == "fill":
            await page.fill(args["selector"], args.get("value", ""))
            return "Filled."

        if action == "type":
            await page.locator(args["selector"]).press_sequentially(
                args.get("value", ""),
                delay=20,
            )
            return "Typed."

        if action == "press":
            await page.press(args["selector"], args.get("value", "Enter"))
            return "Pressed key."

        if action == "text":
            text = await page.locator("body").inner_text()
            return text[:MAX_TOOL_OUTPUT]

        if action == "screenshot":
            folder = self.workspace / ".magnus" / "screenshots"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"browser-{len(list(folder.iterdir())) + 1}.png"
            await page.screenshot(path=str(path), full_page=True)
            return str(path)

        if action == "scroll":
            amount = 800 if args.get("direction", "down") == "down" else -800
            await page.mouse.wheel(0, amount)
            return "Scrolled."

        if action == "wait_for":
            await page.wait_for_selector(args["selector"], timeout=30000)
            return "Selector appeared."

        if action == "close":
            await self.close()
            return "Browser closed."

        raise ValueError(f"Unknown browser action: {action}")

    async def close(self):
        if self.browser is not None:
            await self.browser.close()
            self.browser = None
            self.page = None

        if self.playwright is not None:
            await self.playwright.stop()
            self.playwright = None


class LLM:
    def __init__(self, spec: dict[str, Any]):
        self.spec = spec
        self.backend = spec.get("backend", "openai-compatible")
        self.api_key = os.environ.get(
            spec.get("api_key_env", "HF_TOKEN"),
            "local",
        )

        if self.backend == "openai-compatible":
            from openai import AsyncOpenAI

            base_url = spec.get("base_url", "")

            if not base_url or "${" in base_url:
                raise RuntimeError(
                    f"Missing endpoint for model {spec.get('id')}"
                )

            self.client = AsyncOpenAI(
                base_url=base_url,
                api_key=self.api_key or "local",
                timeout=180,
                max_retries=2,
            )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if self.backend == "hf":
            return await self.chat_hf(messages, tools)

        response = await self.client.chat.completions.create(
            model=self.spec["model"],
            messages=messages,
            tools=tools,
            temperature=0.2,
        )

        message = response.choices[0].message
        calls = []

        for call in message.tool_calls or []:
            calls.append({
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments or "{}",
                },
            })

        return {
            "content": message.content or "",
            "tool_calls": calls,
        }

    async def chat_hf(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        from huggingface_hub import InferenceClient

        client = InferenceClient(token=self.api_key)
        kwargs = {
            "model": self.spec["model"],
            "messages": messages,
            "tools": tools,
        }

        if provider := self.spec.get("hf_provider"):
            kwargs["provider"] = provider

        response = await asyncio.to_thread(
            client.chat_completion,
            **kwargs,
        )

        raw = response if isinstance(response, dict) else response.to_dict()
        message = raw["choices"][0]["message"]
        calls = []

        for index, call in enumerate(message.get("tool_calls") or []):
            function = call.get("function", {})
            arguments = function.get("arguments", "{}")

            if isinstance(arguments, dict):
                arguments = json.dumps(arguments)

            calls.append({
                "id": call.get("id", f"call_{index}"),
                "type": "function",
                "function": {
                    "name": function.get("name", ""),
                    "arguments": arguments,
                },
            })

        return {
            "content": message.get("content") or "",
            "tool_calls": calls,
        }


class Agent:
    def __init__(
        self,
        spec: dict[str, Any],
        workspace: Path,
        max_steps: int = 30,
        allowed_tools: set[str] | None = None,
        mode: str = DEFAULT_MODE,
        on_event=None,
    ):
        self.spec = spec
        self.workspace = workspace.resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.max_steps = max_steps
        self.mode = mode if mode in MODES else DEFAULT_MODE
        self.allowed_tools = allowed_tools or set(MODES[self.mode]["tools"])
        self.on_event = on_event
        self.llm = LLM(spec)
        self.sandbox = Sandbox(self.workspace)
        self.browser = Browser(self.workspace)
        self.plan: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are Magnus, an autonomous software and research agent. "
                    "Use the available tools to complete tasks. Inspect before "
                    "modifying files, maintain a plan for multi-step work, and "
                    "verify results. Use the Docker sandbox for shell commands "
                    "and Python execution. Never claim an action succeeded "
                    "unless tool output confirms it. Ask the user only when "
                    "necessary information is missing. "
                    + MODES[self.mode]["prompt"]
                ),
            }
        ]

    async def _emit(self, event: dict[str, Any]):
        if self.on_event is None:
            return

        try:
            outcome = self.on_event(event)

            if asyncio.iscoroutine(outcome):
                await outcome
        except Exception:
            pass

    def schemas(self) -> list[dict[str, Any]]:
        return [
            item
            for item in TOOLS
            if item["function"]["name"] in self.allowed_tools
        ]

    def save(self):
        path = self.workspace / ".magnus" / "conversation.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.messages, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load(self):
        path = self.workspace / ".magnus" / "conversation.json"

        if not path.exists():
            return

        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return

        if isinstance(stored, list) and stored:
            self.messages = stored

    def checkpoint(self, label: str = "") -> str:
        import shutil

        folder = self.workspace / ".magnus" / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = f"{label or 'checkpoint'}".strip().replace(" ", "-")
        target = folder / stamp

        if target.exists():
            shutil.rmtree(target)

        target.mkdir(parents=True)
        ignored = {".magnus", ".git", "node_modules", "__pycache__"}

        for path in self.workspace.rglob("*"):
            if not path.is_file():
                continue

            if any(part in ignored for part in path.parts):
                continue

            destination = target / path.relative_to(self.workspace)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)

        return str(target)

    def restore(self, label: str) -> str:
        import shutil

        source = self.workspace / ".magnus" / "checkpoints" / label

        if not source.is_dir():
            raise ValueError(f"Unknown checkpoint: {label}")

        for path in source.rglob("*"):
            if not path.is_file():
                continue

            destination = self.workspace / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)

        return f"Restored checkpoint {label}"

    async def run(self, prompt: str) -> str:
        self.messages.append({"role": "user", "content": prompt})
        await self._emit({"type": "user", "text": prompt})

        for step in range(self.max_steps):
            await self._emit({"type": "step", "step": step + 1})

            reply = await self.llm.chat(self.messages, self.schemas())
            calls = reply["tool_calls"]
            content = reply["content"]

            assistant: dict[str, Any] = {
                "role": "assistant",
                "content": content or "",
            }

            if calls:
                assistant["tool_calls"] = calls

            self.messages.append(assistant)

            if content:
                await self._emit({"type": "assistant", "text": content})

            if not calls:
                self.save()
                answer = content or "The model returned no response."
                await self._emit({"type": "done", "answer": answer})
                return answer

            for call in calls:
                name = call["function"]["name"]
                raw_arguments = call["function"].get("arguments") or "{}"

                try:
                    arguments = (
                        json.loads(raw_arguments)
                        if isinstance(raw_arguments, str)
                        else raw_arguments
                    )
                except json.JSONDecodeError:
                    arguments = {}

                await self._emit({
                    "type": "tool_call",
                    "name": name,
                    "arguments": arguments,
                    "id": call.get("id", name),
                })

                try:
                    result = await self.dispatch(name, arguments)
                except Termination as exc:
                    self.save()
                    answer = str(exc)
                    await self._emit({"type": "done", "answer": answer})
                    return answer
                except Exception as exc:
                    result = f"ERROR: {type(exc).__name__}: {exc}"

                self.messages.append({
                    "role": "tool",
                    "tool_call_id": call.get("id", name),
                    "content": result,
                })

                await self._emit({
                    "type": "tool_result",
                    "name": name,
                    "id": call.get("id", name),
                    "result": result[:20000],
                    "is_error": result.startswith("ERROR:"),
                })

                if name == "update_plan":
                    await self._emit({
                        "type": "plan",
                        "steps": self.plan,
                    })

            self.save()

        answer = "Maximum agent steps reached."
        await self._emit({"type": "done", "answer": answer})
        return answer

    async def dispatch(self, name: str, args: dict[str, Any]) -> str:
        if name == "shell":
            return await self.sandbox.exec(
                args["command"],
                timeout=int(args.get("timeout", 120)),
            )

        if name == "python_exec":
            return await self.sandbox.exec(
                args["code"],
                timeout=int(args.get("timeout", 120)),
                python_code=True,
            )

        if name == "read_file":
            path = safe_path(self.workspace, args["path"])
            limit = int(args.get("max_bytes", 100000))
            return path.read_bytes()[:limit].decode(
                "utf-8",
                errors="replace",
            )

        if name == "write_file":
            path = safe_path(self.workspace, args["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(args["content"], encoding="utf-8")
            return f"Wrote {path}"

        if name == "edit_file":
            path = safe_path(self.workspace, args["path"])
            original = path.read_text(encoding="utf-8")
            old = args["old_text"]
            new = args["new_text"]

            if old not in original:
                return "Exact old_text was not found."

            count = original.count(old)

            if not args.get("replace_all") and count > 1:
                return (
                    f"old_text occurs {count} times; "
                    "use replace_all."
                )

            path.write_text(
                original.replace(
                    old,
                    new,
                    -1 if args.get("replace_all") else 1,
                ),
                encoding="utf-8",
            )

            return f"Edited {path}"

        if name == "list_files":
            base = safe_path(self.workspace, args.get("path", "."))
            ignored = {
                ".git",
                ".venv",
                "node_modules",
                "__pycache__",
                ".cache",
            }
            files = []

            for path in base.rglob("*"):
                if not path.is_file():
                    continue

                if any(part in ignored for part in path.parts):
                    continue

                files.append(
                    str(path.relative_to(self.workspace))
                )

            limit = int(args.get("max_results", 500))
            return "\n".join(sorted(files)[:limit])

        if name == "search_files":
            base = safe_path(self.workspace, args.get("path", "."))
            pattern = re.compile(args["pattern"])
            limit = int(args.get("max_results", 100))
            results = []

            for path in base.rglob("*"):
                if not path.is_file():
                    continue

                if any(
                    part in {".git", ".venv", "node_modules"}
                    for part in path.parts
                ):
                    continue

                try:
                    lines = path.read_text(
                        encoding="utf-8",
                        errors="ignore",
                    ).splitlines()
                except OSError:
                    continue

                for number, line in enumerate(lines, 1):
                    if pattern.search(line):
                        results.append(
                            f"{path.relative_to(self.workspace)}:"
                            f"{number}: {line}"
                        )

                        if len(results) >= limit:
                            return "\n".join(results)

            return "\n".join(results) or "No matches."

        if name == "git_status":
            result = subprocess.run(
                ["git", "status", "--short", "--branch"],
                cwd=self.workspace,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return result.stdout + result.stderr

        if name == "git_diff":
            result = subprocess.run(
                ["git", "diff"],
                cwd=self.workspace,
                capture_output=True,
                text=True,
                timeout=30,
            )
            limit = int(args.get("max_bytes", 100000))
            return (result.stdout + result.stderr)[:limit]

        if name == "web_search":
            query = args["query"]
            limit = int(args.get("max_results", 8))

            async with httpx.AsyncClient(
                timeout=30,
                follow_redirects=True,
                headers={
                    "User-Agent": "Mozilla/5.0 MagnusAgent/0.1"
                },
            ) as client:
                response = await client.get(
                    "https://html.duckduckgo.com/html/",
                    params={"q": query},
                )
                response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")
            rows = []

            for anchor in soup.select("a.result__a")[:limit]:
                rows.append({
                    "title": anchor.get_text(" ", strip=True),
                    "url": anchor.get("href", ""),
                })

            return json.dumps(rows, indent=2, ensure_ascii=False)

        if name == "web_get":
            async with httpx.AsyncClient(
                timeout=60,
                follow_redirects=True,
            ) as client:
                response = await client.get(args["url"])
                limit = int(args.get("max_bytes", 100000))

                return (
                    f"HTTP {response.status_code}\n"
                    "Content-Type: "
                    f"{response.headers.get('content-type')}\n\n"
                    f"{response.text[:limit]}"
                )

        if name == "browser":
            return await self.browser.act(args)

        if name == "update_plan":
            if "steps" in args:
                self.plan = args["steps"]

            return json.dumps(self.plan, indent=2)

        if name == "memory":
            path = self.workspace / ".magnus" / "memory.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)

            if args["action"] == "write":
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "timestamp": asyncio.get_running_loop().time(),
                        "text": args.get("text", ""),
                    }) + "\n")

                return "Note stored."

            lines = path.read_text(
                encoding="utf-8"
            ).splitlines()
            limit = int(args.get("limit", 50))
            return "\n".join(lines[-limit:])

        if name == "ask_user":
            if not sys.stdin.isatty():
                return (
                    "No interactive terminal is available "
                    "for this tool."
                )

            question = args["question"]
            answer = await asyncio.to_thread(
                input,
                f"\n{question}\n> ",
            )
            return answer

        if name == "mcp_list":
            return await self.mcp_list()

        if name == "mcp_call":
            return await self.mcp_call(
                args["server"],
                args["tool"],
                args.get("arguments", {}),
            )

        if name == "delegate":
            subagent = Agent(
                self.spec,
                self.workspace,
                max_steps=int(args.get("max_steps", 8)),
                allowed_tools=DELEGATE_TOOLS,
            )
            return await subagent.run(args["task"])

        if name == "heretic":
            timeout = int(args.get("timeout", 3600))
            argv = [str(item) for item in args["argv"]]

            try:
                result = subprocess.run(
                    ["heretic", *argv],
                    cwd=self.workspace,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
            except FileNotFoundError:
                return (
                    "heretic is not installed or is not on PATH."
                )
            except subprocess.TimeoutExpired:
                return (
                    f"heretic timed out after {timeout} seconds."
                )

            return (result.stdout + result.stderr)[-MAX_TOOL_OUTPUT:]

        if name == "terminate":
            raise Termination(
                args.get("answer", "Task terminated.")
            )

        raise ValueError(f"Unknown tool: {name}")

    async def mcp_session(self, server_name: str):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        config = json.loads(
            MCP_FILE.read_text(encoding="utf-8")
        )
        servers = config.get("mcpServers", {})

        if server_name not in servers:
            raise ValueError(
                f"Unknown MCP server: {server_name}"
            )

        server = servers[server_name]
        params = StdioServerParameters(
            command=server["command"],
            args=server.get("args", []),
            env={
                **os.environ,
                **server.get("env", {}),
            },
        )

        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session

    async def mcp_list(self) -> str:
        config = json.loads(
            MCP_FILE.read_text(encoding="utf-8")
        )
        servers = config.get("mcpServers", {})
        output = {}

        for name in servers:
            try:
                async with self.mcp_session(name) as session:
                    result = await session.list_tools()

                    output[name] = [
                        {
                            "name": tool.name,
                            "description": tool.description,
                            "inputSchema": tool.inputSchema,
                        }
                        for tool in result.tools
                    ]
            except Exception as exc:
                output[name] = {"error": str(exc)}

        return json.dumps(output, indent=2, ensure_ascii=False)

    async def mcp_call(
        self,
        server: str,
        tool: str,
        arguments: dict[str, Any],
    ) -> str:
        async with self.mcp_session(server) as session:
            result = await session.call_tool(tool, arguments)
            parts = []

            for item in result.content:
                text = getattr(item, "text", None)
                parts.append(
                    text if text is not None else str(item)
                )

            return "\n".join(parts)

    async def close(self):
        await self.browser.close()


app = typer.Typer(add_completion=False)


@app.command()
def run(
    task: str,
    model_id: str = DEFAULT_MODEL,
    workspace: str = "./workspace",
    max_steps: int = 30,
):
    """Run one autonomous task."""
    agent = Agent(
        choose_model(model_id),
        Path(workspace),
        max_steps=max_steps,
    )

    try:
        answer = asyncio.run(agent.run(task))
    finally:
        asyncio.run(agent.close())

    console.print(answer)


@app.command()
def chat(
    model_id: str = DEFAULT_MODEL,
    workspace: str = "./workspace",
    max_steps: int = 30,
):
    """Start an interactive terminal session."""
    agent = Agent(
        choose_model(model_id),
        Path(workspace),
        max_steps=max_steps,
    )

    console.print(
        "[bold green]Magnus ready. Type /exit to quit.[/bold green]"
    )

    try:
        while True:
            prompt = input("\nYou> ").strip()

            if prompt in {"/exit", "/quit"}:
                break

            if not prompt:
                continue

            console.print(asyncio.run(agent.run(prompt)))
    finally:
        asyncio.run(agent.close())


@app.command()
def models():
    """List configured models."""
    table = Table("ID", "Repository", "Mode", "Verified")
    table.add_column("ID", style="cyan")
    table.add_column("Repository")
    table.add_column("Mode")
    table.add_column("Verified")

    for model in load_models():
        table.add_row(
            model["id"],
            model["repo"],
            model.get("mode", ""),
            "yes" if model.get("verified") else "not inspected",
        )

    console.print(table)


@app.command("sandbox-build")
def sandbox_build():
    """Build the Docker sandbox image."""
    subprocess.run(
        [
            "docker",
            "build",
            "-f",
            str(ROOT / "docker" / "Dockerfile"),
            "-t",
            "magnus-sandbox:latest",
            str(ROOT),
        ],
        check=True,
    )


@app.command()
def serve(
    model_id: str = DEFAULT_MODEL,
    workspace: str = "./workspace",
    host: str = "127.0.0.1",
    port: int = 8765,
):
    """Run the web UI, REST API, and streaming chat server."""
    import uvicorn

    from server import create_app

    api = create_app(
        default_model=model_id,
        workspace=Path(workspace),
    )
    uvicorn.run(api, host=host, port=port)


@app.command("mcp-serve")
def mcp_serve(
    model_id: str = DEFAULT_MODEL,
    workspace: str = "./workspace",
):
    """Expose the agent as an MCP tool for IDE clients."""
    try:
        from mcp.server.mcpserver import MCPServer as FastMCP
    except ImportError:
        from mcp.server.fastmcp import FastMCP

    server = FastMCP("magnus")

    @server.tool()
    async def magnus_task(
        task: str,
        requested_model: str = model_id,
        max_steps: int = 30,
    ) -> str:
        """Run a complete task using the Magnus agent."""
        agent = Agent(
            choose_model(requested_model),
            Path(workspace),
            max_steps=max_steps,
        )

        try:
            return await agent.run(task)
        finally:
            await agent.close()

    server.run()


if __name__ == "__main__":
    app()
