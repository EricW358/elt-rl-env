"""A sandbox that is a local Docker container.

One sandbox = one container = the "computer" the model works on for ONE attempt.
It is started from ELT-Bench's `elt-swe` image (Python, dbt, Terraform) on the
same Docker network as Airbyte and the data sources, so commands inside it can
reach them by name.

It implements the tinker-cookbook's SandboxInterface (the same interface the
cookbook's cloud sandbox implements), so cookbook tools that take a sandbox
work with it unchanged.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

from tinker_cookbook.sandbox.sandbox_interface import SandboxResult

DEFAULT_IMAGE = "elt-swe"
DEFAULT_NETWORK = "elt-docker_elt_network"
DEFAULT_MAX_OUTPUT_BYTES = 128 * 1024
TIMEOUT_EXIT_CODE = 124  # the exit code the `timeout` command uses


async def _docker(*args: str, stdin: bytes | None = None, timeout: float = 120) -> tuple[int, bytes, bytes]:
    """Run one `docker ...` command on this machine and return (exit code, stdout, stderr)."""
    process = await asyncio.create_subprocess_exec(
        "docker",
        *args,
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(stdin), timeout=timeout)
    except asyncio.TimeoutError:
        process.kill()
        await process.wait()
        return TIMEOUT_EXIT_CODE, b"", f"docker {args[0]} timed out after {timeout}s".encode()
    return process.returncode or 0, stdout, stderr


def _clip(data: bytes, limit: int) -> str:
    """Decode output and cut it to `limit` bytes, saying so if anything was cut."""
    text = data[:limit].decode(errors="replace")
    if len(data) > limit:
        text += f"\n[output truncated: showing the first {limit} of {len(data)} bytes]"
    return text


class DockerSandbox:
    def __init__(self, container: str):
        self.container = container

    # ---------------------------------------------------------------- lifecycle

    @classmethod
    async def create(
        cls,
        workspace_source: Path | None = None,
        workspace_target: str = "/workspace",
        image: str = DEFAULT_IMAGE,
        network: str = DEFAULT_NETWORK,
    ) -> "DockerSandbox":
        """Start a fresh container. If `workspace_source` is given, copy that
        folder's contents into the container at `workspace_target`."""
        name = f"elt-rl-{uuid.uuid4().hex[:10]}"
        code, _, stderr = await _docker(
            "run", "-d", "--name", name, "--network", network,
            "--label", "elt-rl=1",  # lets you find leftovers: docker ps -a --filter label=elt-rl=1
            image, "sleep", "infinity",
        )
        if code != 0:
            raise RuntimeError(f"Could not start the sandbox container: {stderr.decode(errors='replace')}")
        sandbox = cls(name)
        if workspace_source is not None:
            # "<folder>/." means "the contents of the folder".
            code, _, stderr = await _docker("cp", f"{Path(workspace_source)}/.", f"{name}:{workspace_target}")
            if code != 0:
                await sandbox.cleanup()
                raise RuntimeError(f"Could not copy the task files in: {stderr.decode(errors='replace')}")
        return sandbox

    async def cleanup(self) -> None:
        """Stop and delete the container, and everything inside it."""
        await _docker("rm", "-f", self.container)

    # ------------------------------------------------- SandboxInterface methods

    @property
    def sandbox_id(self) -> str:
        return self.container

    async def send_heartbeat(self, timeout: int = 30) -> None:
        """Nothing to do: a local container does not expire on its own."""

    async def run_command(
        self,
        command: str,
        workdir: str | None = None,
        timeout: int = 60,
        max_output_bytes: int | None = None,
    ) -> SandboxResult:
        """Run a shell command inside the container."""
        limit = max_output_bytes or DEFAULT_MAX_OUTPUT_BYTES
        args = ["exec"]
        if workdir:
            args += ["-w", workdir]
        # `timeout` runs INSIDE the container, so a command that runs too long
        # is really killed there. Killing only the docker client would leave it
        # running in the container.
        args += [self.container, "timeout", "--signal=KILL", f"{int(timeout)}s", "bash", "-lc", command]
        code, stdout, stderr = await _docker(*args, timeout=timeout + 15)
        if code in (TIMEOUT_EXIT_CODE, 137):  # 137 = killed by `timeout --signal=KILL`
            return SandboxResult(
                stdout=_clip(stdout, limit),
                stderr=_clip(stderr, limit) + f"\n[command stopped: it ran longer than {int(timeout)} seconds]",
                exit_code=TIMEOUT_EXIT_CODE,
            )
        return SandboxResult(stdout=_clip(stdout, limit), stderr=_clip(stderr, limit), exit_code=code)

    async def read_file(self, path: str, max_bytes: int | None = None, timeout: int = 60) -> SandboxResult:
        """Read a file from inside the container."""
        if max_bytes is not None:
            args = ["exec", self.container, "head", "-c", str(int(max_bytes)), "--", path]
        else:
            args = ["exec", self.container, "cat", "--", path]
        code, stdout, stderr = await _docker(*args, timeout=timeout)
        return SandboxResult(
            stdout=stdout.decode(errors="replace"), stderr=stderr.decode(errors="replace"), exit_code=code
        )

    async def write_file(
        self, path: str, content: str | bytes, executable: bool = False, timeout: int = 60
    ) -> SandboxResult:
        """Write a file inside the container, creating its folder if needed."""
        data = content.encode() if isinstance(content, str) else content
        # The path is passed as an argument ($1), never pasted into the script,
        # so odd characters in it cannot be misread as shell code.
        script = 'mkdir -p "$(dirname "$1")" && cat > "$1"'
        if executable:
            script += ' && chmod +x "$1"'
        code, stdout, stderr = await _docker(
            "exec", "-i", self.container, "bash", "-c", script, "write_file", path,
            stdin=data, timeout=timeout,
        )
        return SandboxResult(
            stdout=stdout.decode(errors="replace"), stderr=stderr.decode(errors="replace"), exit_code=code
        )