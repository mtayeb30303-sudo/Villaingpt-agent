"""OpenManus CLI: interactive agent REPL plus model management commands."""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys

from rich.console import Console
from rich.panel import Panel

from openmanus.agent.loop import Agent
from openmanus.config import STORAGE, abliteration_key, hf_token
from openmanus.models import MODELS, get, table
from openmanus.models.openai_compat import OpenAICompatModel
from openmanus.tools.registry import default_registry

console = Console()

BANNER = """[bold cyan]OpenManus[/] - Manus-style general agent
agent loop | tools | sandbox | CLI | models"""


def build_model(args: argparse.Namespace) -> OpenAICompatModel:
    if args.model.startswith("abliteration:"):
        model_id = args.model.split(":", 1)[1]
        return OpenAICompatModel.abliteration(model_id)
    if args.model.startswith("hf:"):
        return OpenAICompatModel.hf_router(args.model.split(":", 1)[1])
    if args.model.startswith("openrouter:"):
        from openmanus.config import openrouter_key

        if not openrouter_key():
            raise RuntimeError("Set OPENROUTER_API_KEY first")
        return OpenAICompatModel(
            args.model.split(":", 1)[1],
            "https://openrouter.ai/api/v1",
            openrouter_key(),
        )
    spec = get(args.model)
    if spec.kind == "abliteration-api":
        return OpenAICompatModel.abliteration(spec.repo)
    if spec.kind in ("hf-router", "hf-local"):
        return OpenAICompatModel.hf_router(spec.repo)
    raise RuntimeError(
        f"Model {spec.name} is a {spec.kind} model; start a llama.cpp server and pass "
        f"--base-url http://127.0.0.1:8080/v1 --model {spec.repo}"
    )


def cmd_models(args: argparse.Namespace) -> None:
    if args.action == "list":
        console.print(table())
        state = "OK" if STORAGE.meets_minimum() else "BELOW POLICY"
        console.print(
            f"\n[dim]disk: {STORAGE.free_gb():.0f} GB free "
            f"(policy floor {STORAGE.min_free_gb:.0f} GB) -> {state}[/]"
        )
        console.print(f"[dim]cache root: {STORAGE.root}[/]")
        if not hf_token():
            console.print("[yellow]HF_TOKEN not set - downloads and hf: routing disabled[/]")
        if not abliteration_key():
            console.print("[yellow]ABLITERATION_API_KEY not set - abliteration: models disabled[/]")
        return
    if args.action == "show":
        spec = get(args.name)
        console.print(
            Panel(json.dumps(spec.__dict__, indent=2, default=str), title=spec.name)
        )
        return
    if args.action == "download":
        spec = get(args.name)
        if spec.kind != "gguf-local":
            console.print(f"[red]{spec.name} is {spec.kind}, not a downloadable GGUF[/]")
            sys.exit(1)
        from openmanus.models.gguf import download_gguf

        console.print(f"downloading {spec.repo} (checking {STORAGE.min_free_gb:.0f} GB floor)...")
        path = download_gguf(spec.repo, spec.gguf_file, needed_gb=spec.est_size_gb)
        console.print(f"[green]saved:[/] {path}")
        console.print(f"serve it: llama-server -m {path} --port 8080")
        return


def cmd_check(args: argparse.Namespace) -> None:
    free = STORAGE.free_gb()
    console.print(f"disk free: [bold]{free:.0f} GB[/] (required >= {STORAGE.min_free_gb:.0f} GB)")
    console.print(f"HF_TOKEN: {'set' if hf_token() else 'MISSING'}")
    console.print(f"ABLITERATION_API_KEY: {'set' if abliteration_key() else 'MISSING'}")
    console.print(f"heretic (decensoring): {_heretic_available() or 'not installed'}")


HERETIC_INSTALL = (
    "pip install -e '.[heretic]'   # or: pip install heretic-llm\n"
    "then re-run: openmanus heretic <model-or-repo>"
)


def _heretic_available() -> str:
    """Path to the heretic executable if installed, else empty string."""
    exe = shutil.which("heretic")
    if exe:
        return exe
    try:  # module form, e.g. `python -m heretic`
        if importlib.util.find_spec("heretic") is not None:
            return sys.executable + " -m heretic"
    except (ImportError, ValueError):
        pass
    return ""


def cmd_heretic(args: argparse.Namespace) -> None:
    """Run p-e-w/heretic to decensor (abliterate) a local model.

    Heretic rewrites weights, so it needs the model on local disk plus a GPU or
    a long CPU run; it is never executed inside the hosted web container.
    """
    available = _heretic_available()
    if not available:
        console.print("[yellow]heretic is not installed.[/]")
        console.print(HERETIC_INSTALL)
        sys.exit(1)
    model = args.model_target
    if not model:
        console.print("[red]give a model path or hub repo, e.g. openmanus heretic ./models/model.gguf[/]")
        sys.exit(1)
    if model in {m.name for m in MODELS}:
        spec = get(model)
        model = spec.repo or model
        console.print(f"[dim]registry {spec.name} -> {model}[/]")
    free = STORAGE.free_gb()
    if free < STORAGE.min_free_gb:
        console.print(
            f"[red]only {free:.0f} GB free; decensoring needs at least "
            f"{STORAGE.min_free_gb:.0f} GB working space[/]"
        )
        sys.exit(1)
    cmd = [available.split()[0], model, *args.heretic_args]
    if available.endswith(" -m heretic"):
        cmd = [sys.executable, "-m", "heretic", model, *args.heretic_args]
    console.print(f"[dim]running: {' '.join(cmd)}[/]")
    try:
        proc = subprocess.run(cmd)
    except KeyboardInterrupt:
        sys.exit(130)
    sys.exit(proc.returncode)


def cmd_run(args: argparse.Namespace) -> None:
    model = build_model(args)
    if args.base_url:
        model.api_base = args.base_url
    registry, tracker = default_registry(root=args.workspace, sandbox=args.sandbox)
    agent = Agent(model, registry, tracker, max_steps=args.max_steps)
    result = agent.run(args.objective)
    console.print(Panel(result.final_answer, title="result"))
    if result.truncated:
        sys.exit(2)


def cmd_chat(args: argparse.Namespace) -> None:
    model = build_model(args)
    registry, tracker = default_registry(root=args.workspace, sandbox=args.sandbox)
    agent = Agent(model, registry, tracker, max_steps=args.max_steps)
    console.print(BANNER)
    console.print("[dim]type an objective; /plan shows the task list; /exit quits[/]")
    history = []
    while True:
        try:
            text = console.input("[bold green]you>[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in ("/exit", "/quit"):
            break
        if text == "/plan":
            console.print(tracker.render())
            continue
        if not text:
            continue
        result = agent.run(text, history=history)
        from openmanus.models.base import Message

        history.append(Message(role="user", content=text))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="openmanus", description=BANNER)
    parser.add_argument("--model", default="abliteration:abliterated-model-large-flash",
                        help="abliteration:<id> | hf:<repo> | openrouter:<id> | registry name")
    parser.add_argument("--base-url", default="", help="override OpenAI-compatible base URL")
    parser.add_argument("--sandbox", choices=["local", "docker"], default="local")
    parser.add_argument("--workspace", default="workspace")
    parser.add_argument("--max-steps", type=int, default=40)
    sub = parser.add_subparsers(dest="command")

    m = sub.add_parser("models", help="list/show/download models")
    m.add_argument("action", choices=["list", "show", "download"])
    m.add_argument("name", nargs="?", default="")
    m.set_defaults(func=cmd_models)

    c = sub.add_parser("check", help="verify keys and storage")
    c.set_defaults(func=cmd_check)

    h = sub.add_parser("heretic", help="decensor (abliterate) a local model with p-e-w/heretic")
    h.add_argument("model_target", nargs="?", default="", help="GGUF/safetensors path or HF repo")
    h.add_argument("heretic_args", nargs=argparse.REMAINDER, help="extra args passed to heretic")
    h.set_defaults(func=cmd_heretic)

    r = sub.add_parser("run", help="run one objective end-to-end")
    r.add_argument("objective")
    r.set_defaults(func=cmd_run)

    ch = sub.add_parser("chat", help="interactive agent REPL")
    ch.set_defaults(func=cmd_chat)

    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        args.func = cmd_chat
        if args.command not in ("chat", None):
            parser.print_help()
            return
    try:
        args.func(args)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/]")
        sys.exit(1)


if __name__ == "__main__":
    main()
