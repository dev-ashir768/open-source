"""Disposable working copy for one agent run (Phase 4).

The agent never edits the real repository. Each run gets:
    1. a COPY of the repo (secrets and .git left out),
    2. a fresh git repo (kept beside the copy) with one "baseline" commit,
    3. at the end, `git diff` against the baseline = the agent's proposed change.

That diff is what the platform would show the developer to accept or reject.
The original repo is untouched whatever the model does.

The baseline git repository lives NEXT TO the workspace, not inside it
(<name>-workspace/ and <name>-workspace.git/). So:
  - agent tools cannot reach it (it is outside the workspace root), and
  - a build/lint script running in the Docker container cannot see it either,
    because only the workspace folder is mounted. A malicious package.json
    script therefore cannot rewrite history to hide its changes from the diff.
"""

import os
import shutil
import subprocess
from pathlib import Path

# Never copied into the sandbox. The policy already blocks reading .env, but a
# secret that is not in the sandbox cannot leak even if a policy check had a bug
# (defense in depth). node_modules is large and rebuilt by the build step.
EXCLUDED_NAMES = {".git", "node_modules"}
EXCLUDED_PREFIXES = (".env",)  # .env, .env.local, .env.production ...

MAX_DIFF_CHARS = 200_000


class SandboxError(Exception):
    pass


def _ignore(directory, names):
    return {
        name for name in names
        if name in EXCLUDED_NAMES or name.startswith(EXCLUDED_PREFIXES)
    }


def git_dir_for(sandbox):
    sandbox = Path(sandbox)
    return sandbox.with_name(sandbox.name + ".git")


def _git(workdir, *args):
    """Run git in the sandbox with no user/global config.

    The user's global config could add hooks, commit signing or aliases.
    Isolating it makes the run reproducible and keeps the sandbox from
    executing anything configured outside it.
    """
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
    }
    result = subprocess.run(
        ["git", f"--git-dir={git_dir_for(workdir)}", f"--work-tree={workdir}",
         "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
         "-c", "user.name=agent-sandbox", "-c", "user.email=agent@sandbox.local",
         *args],
        cwd=workdir, env=env, capture_output=True, text=True, timeout=60,
    )
    if result.returncode != 0:
        raise SandboxError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def create(repo, destination):
    """Copy `repo` to `destination` and commit a baseline. Returns the sandbox path."""
    source = Path(repo).resolve(strict=True)
    target = Path(destination)
    if target.exists() or git_dir_for(target).exists():
        raise SandboxError(f"sandbox destination already exists: {target}")
    # symlinks=True copies a symlink as a link instead of copying what it points
    # to, so a link to ../jetrique-backend does not pull that content in.
    # policy.Workspace.resolve() then blocks the link if the agent uses it.
    shutil.copytree(source, target, symlinks=True, ignore=_ignore)
    git_dir_for(target).mkdir()
    _git(target, "init", "--quiet")
    _git(target, "add", "--all")
    _git(target, "commit", "--quiet", "--allow-empty", "-m", "baseline")
    return target.resolve()


def diff(sandbox):
    """Everything the agent changed since the baseline, as a unified diff.

    `add --all` first so new and deleted files show up too, not only edits.
    """
    _git(sandbox, "add", "--all")
    patch = _git(sandbox, "diff", "--cached", "--no-color", "--no-ext-diff", "HEAD")
    if len(patch) > MAX_DIFF_CHARS:
        raise SandboxError(f"diff is larger than {MAX_DIFF_CHARS} characters")
    return patch


def changed_files(sandbox):
    """Paths changed since the baseline, with git's status letter (A/M/D)."""
    _git(sandbox, "add", "--all")
    out = _git(sandbox, "diff", "--cached", "--name-status", "HEAD")
    return [line.split("\t", 1) for line in out.splitlines() if line.strip()]
