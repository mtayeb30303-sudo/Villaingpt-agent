"""Docker-based isolated sandbox (optional: pip install 'openmanus[sandbox-docker]')."""
from __future__ import annotations

from pathlib import Path

from openmanus.sandbox.base import BaseSandbox, ExecResult


class DockerSandbox(BaseSandbox):
    name = "docker"

    def __init__(self, image: str = "python:3.12-slim", root: str | Path = "workspace") -> None:
        try:
            import docker  # type: ignore
        except ImportError as exc:
            raise RuntimeError("docker SDK not installed. Run: pip install 'openmanus[sandbox-docker]'") from exc
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._client = docker.from_env()
        self.image = image

    def run(self, command: str, cwd: str = "", timeout: float = 120.0) -> ExecResult:
        container = self._client.containers.run(
            self.image,
            command=["bash", "-lc", command],
            working_dir="/workspace" + ("/" + cwd if cwd else ""),
            volumes={str(self.root): {"bind": "/workspace", "mode": "rw"}},
            detach=True,
            network_disabled=False,
        )
        try:
            result = container.wait(timeout=timeout)
            stdout = container.logs(stdout=True, stderr=False).decode("utf-8", "replace")
            stderr = container.logs(stdout=False, stderr=True).decode("utf-8", "replace")
            return ExecResult(stdout, stderr, int(result.get("StatusCode", -1)))
        except Exception as exc:  # timeout or docker error
            container.kill()
            return ExecResult("", str(exc), -1, timed_out=True)
        finally:
            container.remove(force=True)
