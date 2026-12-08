"""Run a project check (lint / test / build) inside a locked-down Docker container.

This is the Execution plane of the brief, in miniature. Everything a check runs
is code the agent may have written (it can edit package.json), so it is
treated as hostile:

    --network none        no internet, no access to Ollama or other services
    --read-only           container filesystem is read-only...
    --tmpfs /tmp          ...except a small scratch /tmp
    --cap-drop ALL        no Linux capabilities (no raw sockets, chown, ...)
    no-new-privileges     setuid binaries cannot raise privileges
    --user 1000:1000      not root inside the container
    --pids-limit          a fork bomb hits a wall
    --memory / --cpus     one check cannot starve the host (or the model)
    timeout + docker kill an infinite loop is stopped
    only the workspace    the real repo, the baseline .git, ~/.ssh, the
    folder is mounted     Docker socket and env vars are NOT visible inside

The image is pinned by digest so every run uses exactly the same toolchain.
"""

import json
import os
import subprocess
import time
import uuid
from pathlib import Path

DOCKER = os.environ.get("DOCKER_BIN", "docker")
IMAGE = os.environ.get(
    "CHECK_IMAGE",
    "node:22-alpine@sha256:4e5e4d771c83a7427bf92fa7706b43a3bb0e0374ff2583319a4af2e46e05e694",
)
ALLOWED_CHECKS = ("lint", "test", "build")
CHECK_TIMEOUT_SECONDS = int(os.environ.get("CHECK_TIMEOUT", "120"))
MAX_CHECK_OUTPUT = 4000


class RunnerError(Exception):
    """The check could not be run at all (not: the check ran and failed)."""


def available_checks(workspace):
    """Allowed checks that this repo's package.json actually defines."""
    package = Path(workspace) / "package.json"
    try:
        scripts = json.loads(package.read_text()).get("scripts", {})
    except (OSError, ValueError, AttributeError):
        return []
    if not isinstance(scripts, dict):
        return []
    return [c for c in ALLOWED_CHECKS if isinstance(scripts.get(c), str)]


def docker_command(workspace, check, container_name):
    return [
        DOCKER, "run", "--rm", "--name", container_name,
        "--network", "none",
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,size=64m",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "1000:1000",
        "--pids-limit", "128",
        "--memory", "512m", "--memory-swap", "512m",
        "--cpus", "1",
        "--env", "HOME=/tmp",
        "--env", "npm_config_cache=/tmp/.npm",
        "--env", "npm_config_update_notifier=false",
        "--mount", f"type=bind,source={workspace},target=/workspace",
        "--workdir", "/workspace",
        IMAGE,
        "npm", "run", "--silent", check,
    ]


def _tail(text, limit=MAX_CHECK_OUTPUT):
    # Errors are usually at the END of build output, so keep the tail.
    return text if len(text) <= limit else "(earlier output cut)\n" + text[-limit:]


def run_check(workspace, check):
    """Returns dict: check, passed, exit_code, timed_out, seconds, output."""
    if check not in ALLOWED_CHECKS:
        raise RunnerError(f"check must be one of: {', '.join(ALLOWED_CHECKS)}")
    workspace = Path(workspace).resolve(strict=True)
    if check not in available_checks(workspace):
        raise RunnerError(f"package.json has no '{check}' script")

    name = f"agent-check-{uuid.uuid4().hex[:12]}"
    command = docker_command(workspace, check, name)
    started = time.monotonic()
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=CHECK_TIMEOUT_SECONDS)
    except FileNotFoundError as exc:
        raise RunnerError("docker CLI not found; is Docker installed?") from exc
    except subprocess.TimeoutExpired as exc:
        # Killing the CLI does not stop the container; kill it by name.
        subprocess.run([DOCKER, "kill", name], capture_output=True, timeout=30)
        partial = (exc.stdout or b"") + (exc.stderr or b"")
        if isinstance(partial, bytes):
            partial = partial.decode(errors="replace")
        return {"check": check, "passed": False, "exit_code": None, "timed_out": True,
                "seconds": round(time.monotonic() - started, 2),
                "output": _tail(partial + f"\n(killed after {CHECK_TIMEOUT_SECONDS}s timeout)")}

    seconds = round(time.monotonic() - started, 2)
    output = (result.stdout + result.stderr).strip()
    if result.returncode == 125:
        # 125 = docker itself failed (daemon down, bad flag), not the check.
        raise RunnerError(f"docker could not start the container: {_tail(output, 500)}")
    if result.returncode == 137:
        output += "\n(container was killed: out of memory)"
    return {"check": check, "passed": result.returncode == 0,
            "exit_code": result.returncode, "timed_out": False,
            "seconds": seconds, "output": _tail(output)}


def format_result(result):
    """The text the model sees."""
    verdict = "PASSED" if result["passed"] else "FAILED"
    detail = "timed out" if result["timed_out"] else f"exit {result['exit_code']}"
    return (f"{verdict}: npm run {result['check']} ({detail}, {result['seconds']}s)\n"
            f"{result['output'] or '(no output)'}")
