"""A sandbox that is just a folder on this machine. FOR TESTS ONLY.

It implements the same SandboxInterface as DockerSandbox, so the environment
cannot tell them apart. It needs no Docker, which is what lets the
credential-free integration test run anywhere.

It gives NO isolation: commands run as you, on your machine. Use it only with
scripted agents whose commands you wrote yourself, never with a model.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import sys
import uuid
from pathlib import Path

from tinker_cookbook.sandbox.sandbox_interface import SandboxResult

WORKSPACE = "/workspace"  # the path the environment uses; here it means `self.root`
TIMEOUT_EXIT_CODE = 124  # the exit code the `timeout` command uses
DEFAULT_MAX_OUTPUT_BYTES = 128 * 1024


def _clip(data: bytes, limit: int) -> str:
    text = data[:limit].decode(errors="replace")
    if len(data) > limit:
        text += f"\n[output truncated: showing the first {limit} of {len(data)} bytes]"
    return text


class LocalSandbox:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.name = f"local-{uuid.uuid4().hex[:10]}"

    @classmethod
    async def create(cls, workspace_source: Path) -> LocalSandbox:
        """Use a copy of `workspace_source` as the sandbox's working folder."""
        root = Path(workspace_source).parent / "local_sandbox"
        shutil.copytree(workspace_source, root)
        return cls(root)

    async def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    @property
    def sandbox_id(self) -> str:
        return self.name

    async def send_heartbeat(self) -> None:
        return None

    def _real(self, path: str | None) -> Path:
        """Translate the environment's /workspace paths to this sandbox's folder."""
        if not path or path == WORKSPACE:
            return self.root
        if path.startswith(WORKSPACE + "/"):
            return self.root / path[len(WORKSPACE) + 1 :]
        return self.root / path if not os.path.isabs(path) else Path(path)

    async def run_command(
        self, command: str, workdir: str | None = None, timeout: int = 60, max_output_bytes: int | None = None
    ) -> SandboxResult:
        limit = max_output_bytes or DEFAULT_MAX_OUTPUT_BYTES
        # Put this Python first on PATH, so `python` inside the sandbox is the
        # same interpreter (with the same packages) that runs the test.
        env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
        process = await asyncio.create_subprocess_exec(
            "bash", "-c", command,
            cwd=self._real(workdir), env=env,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            start_new_session=True,  # so a timeout can stop the command and everything it started
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
            return SandboxResult(stdout="", stderr=f"command timed out after {timeout}s", exit_code=TIMEOUT_EXIT_CODE)
        return SandboxResult(stdout=_clip(stdout, limit), stderr=_clip(stderr, limit), exit_code=process.returncode or 0)

    async def read_file(self, path: str, max_bytes: int | None = None, timeout: int = 60) -> SandboxResult:
        try:
            data = self._real(path).read_bytes()
        except OSError as error:
            return SandboxResult(stdout="", stderr=str(error), exit_code=1)
        return SandboxResult(stdout=data[:max_bytes].decode(errors="replace"), stderr="", exit_code=0)

    async def write_file(
        self, path: str, content: str | bytes, executable: bool = False, timeout: int = 60
    ) -> SandboxResult:
        target = self._real(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content.encode() if isinstance(content, str) else content)
            if executable:
                target.chmod(0o755)
        except OSError as error:
            return SandboxResult(stdout="", stderr=str(error), exit_code=1)
        return SandboxResult(stdout="", stderr="", exit_code=0)
