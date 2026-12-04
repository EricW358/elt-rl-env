"""Smoke test for DockerSandbox. No model, no Tinker, no Snowflake login.

Run from the elt-rl-env folder:
    uv run test_docker_sandbox.py

It starts one sandbox container with the `books` task files in /workspace,
runs a few scripted commands in it (the same idea as the scripted agents in
the toy), and deletes the container.

Needs Docker Desktop running, with Airbyte and the source containers up.
"""

import asyncio
import os
import shutil
import tempfile
from pathlib import Path

from docker_sandbox import DockerSandbox, _docker

ELT_BENCH = Path(os.environ.get("ELT_BENCH_DIR", Path(__file__).resolve().parent.parent / "ELT-Bench"))
TASK = "books"

# Files in the task's input folder that the model must NOT be given.
# snowflake_credential.json is the ADMIN login used for reset and grading.
HOST_ONLY_FILES = ("snowflake_credential.json",)

results: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    results.append((name, passed, detail))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


async def main() -> None:
    task_inputs = ELT_BENCH / "inputs" / TASK
    if not task_inputs.is_dir():
        raise SystemExit(f"Task inputs not found at {task_inputs}. Set ELT_BENCH_DIR or run setup_one_task.sh.")

    # Copy the task files to a temporary folder, leaving the host-only files out.
    staging = Path(tempfile.mkdtemp(prefix="elt_workspace_"))
    workspace = staging / "workspace"
    shutil.copytree(task_inputs, workspace, ignore=shutil.ignore_patterns(*HOST_ONLY_FILES))

    print("Starting a sandbox container ...")
    sandbox = await DockerSandbox.create(workspace_source=workspace)
    print(f"Sandbox: {sandbox.sandbox_id}\n")
    try:
        r = await sandbox.run_command("ls", workdir="/workspace")
        files = r.stdout.split()
        check("task files are in /workspace", {"config.yaml", "data_model.yaml", "schemas"} <= set(files), " ".join(files))
        check("admin credential file was NOT copied in", "snowflake_credential.json" not in files)

        r = await sandbox.run_command("terraform version")
        check("terraform runs", r.exit_code == 0, r.stdout.splitlines()[0] if r.stdout else r.stderr[:80])

        r = await sandbox.run_command("dbt --version 2>&1")
        installed = next((line.strip() for line in r.stdout.splitlines() if "installed" in line), "")
        check("dbt runs", r.exit_code == 0 and bool(installed), installed)

        probe = (
            "python -c \"import socket; "
            "socket.create_connection(('airbyte-abctl-control-plane', 80), 5); "
            "socket.create_connection(('elt-postgres', 5432), 5); "
            "socket.create_connection(('elt-mongodb', 27017), 5); print('ok')\""
        )
        r = await sandbox.run_command(probe)
        check("sandbox can reach Airbyte, Postgres and MongoDB", r.stdout.strip() == "ok", r.stderr.strip()[-120:])

        await sandbox.write_file("/workspace/notes/hello.txt", "written by write_file\n")
        r = await sandbox.read_file("/workspace/notes/hello.txt")
        check("write_file then read_file round trip", r.stdout == "written by write_file\n")

        r = await sandbox.run_command("echo before; sleep 30; echo after", timeout=3)
        check("a command that runs too long is stopped", r.exit_code == 124 and "after" not in r.stdout, f"exit code {r.exit_code}")

        r = await sandbox.run_command("exit 7")
        check("exit codes are reported", r.exit_code == 7, f"exit code {r.exit_code}")
    finally:
        await sandbox.cleanup()
        shutil.rmtree(staging, ignore_errors=True)

    _, names, _ = await _docker("ps", "-a", "--format", "{{.Names}}")
    check("container is removed after cleanup", sandbox.sandbox_id not in names.decode().split())

    failed = [name for name, passed, _ in results if not passed]
    print()
    if failed:
        raise SystemExit(f"{len(failed)} check(s) failed: {', '.join(failed)}")
    print("All sandbox checks passed.")


if __name__ == "__main__":
    asyncio.run(main())