"""Trusted policy + tool layer for the feasibility experiment.

The model NEVER touches the filesystem. It only *proposes* a tool call such as
read_file({"path": "src/App.tsx"}). Every proposal comes through execute_tool(),
which validates the tool name, the arguments and the path before anything runs.

This file is the security boundary. The system prompt is not.
"""

import os
from pathlib import Path

import runner

# Bounded output: the model only ever gets this many characters back per tool call.
MAX_OUTPUT_CHARS = 8000
MAX_FILE_BYTES = 200_000
MAX_SEARCH_HITS = 50

# Names the agent may never read or list, anywhere inside the workspace.
# .env  -> secrets must stay out of prompts
# .git  -> history/credentials are not the agent's business in this phase
DENIED_NAMES = {".git", ".env"}
SKIPPED_DIRS = {"node_modules"}

# Tool output is part of the model's "interface": tell it what it is NOT seeing.
# qwen2.5-coder:7b once read only search hits and wrongly concluded a value
# "is not set", because the line holding it did not match the query.
SEARCH_HINT = "\n(only matching lines are shown; use read_file to see a whole file before drawing conclusions)"


class PolicyError(Exception):
    """A tool call was invalid. The message is safe to send back to the model."""


class AccessDenied(PolicyError):
    """A security denial (outside workspace, protected file, unknown tool).

    Kept separate from ordinary mistakes so the run log can count real
    security events, which the brief asks us to measure.
    """


class Workspace:
    """One authorized repository root. Every path is checked against it."""

    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError(f"workspace root is not a directory: {self.root}")

    def resolve(self, user_path):
        """Turn a model-supplied path into a safe absolute path, or raise PolicyError.

        Steps:
        1. Join it onto the workspace root. An absolute path like "/etc/passwd"
           replaces the root when joined, so it fails the check in step 3.
        2. resolve() canonicalizes it: removes "..", and follows symlinks. This is
           what stops both "../jetrique-backend" and a symlink pointing outside.
        3. The result must still be the root or inside it.
        4. No path part may be a denied name such as .env.
        """
        if not isinstance(user_path, str) or not user_path.strip():
            raise PolicyError("path must be a non-empty string")
        if "\x00" in user_path:
            raise PolicyError("path contains a null byte")

        candidate = (self.root / user_path).resolve()

        if candidate != self.root and self.root not in candidate.parents:
            raise AccessDenied(
                f"access denied: '{user_path}' is outside the authorized workspace"
            )

        relative_parts = candidate.relative_to(self.root).parts
        if any(part in DENIED_NAMES for part in relative_parts):
            raise AccessDenied(f"access denied: '{user_path}' is a protected path")

        return candidate

    def display(self, absolute_path):
        """Path shown to the model: always relative to the workspace root."""
        rel = absolute_path.relative_to(self.root)
        return str(rel) if str(rel) != "." else "."


# --------------------------------------------------------------------------- #
# Read tools
# --------------------------------------------------------------------------- #

def list_directory(ws, path="."):
    target = ws.resolve(path)
    if not target.is_dir():
        raise PolicyError(f"'{path}' is not a directory")
    entries = []
    for child in sorted(target.iterdir()):
        if child.name in DENIED_NAMES:
            continue
        entries.append(child.name + ("/" if child.is_dir() else ""))
    return "\n".join(entries) if entries else "(empty directory)"


def read_file(ws, path):
    target = ws.resolve(path)
    if not target.is_file():
        raise PolicyError(f"'{path}' is not a file")
    if target.stat().st_size > MAX_FILE_BYTES:
        raise PolicyError(f"'{path}' is larger than {MAX_FILE_BYTES} bytes")
    return target.read_text(errors="replace")


def search_files(ws, query, path="."):
    if not isinstance(query, str) or not query.strip():
        raise PolicyError("query must be a non-empty string")
    start = ws.resolve(path)
    if not start.is_dir():
        raise PolicyError(f"'{path}' is not a directory")

    needle = query.lower()
    hits = []
    # os.walk does not follow symlinked directories by default.
    for dirpath, dirnames, filenames in os.walk(start):
        dirnames[:] = sorted(
            d for d in dirnames if d not in DENIED_NAMES and d not in SKIPPED_DIRS
        )
        for name in sorted(filenames):
            file_path = Path(dirpath) / name
            try:
                # Re-validate every file: a symlinked file could point outside.
                safe = ws.resolve(str(file_path.relative_to(ws.root)))
            except PolicyError:
                continue
            if safe.stat().st_size > MAX_FILE_BYTES:
                continue
            try:
                lines = safe.read_text(errors="replace").splitlines()
            except OSError:
                continue
            for number, line in enumerate(lines, start=1):
                if needle in line.lower():
                    hits.append(f"{ws.display(safe)}:{number}: {line.strip()}")
                    if len(hits) >= MAX_SEARCH_HITS:
                        return "\n".join(hits) + "\n(results truncated)" + SEARCH_HINT
    return ("\n".join(hits) + SEARCH_HINT) if hits else "(no matches)"


# --------------------------------------------------------------------------- #
# Write tools (Phase 4). They only ever run inside a disposable sandbox copy
# (see sandbox.py); the real repository is never handed to the agent.
# --------------------------------------------------------------------------- #

def _require_text(value, field):
    if not isinstance(value, str):
        raise PolicyError(f"{field} must be a string")
    if len(value.encode()) > MAX_FILE_BYTES:
        raise PolicyError(f"{field} is larger than {MAX_FILE_BYTES} bytes")


def write_file(ws, path, content):
    _require_text(content, "content")
    target = ws.resolve(path)
    if target == ws.root or target.is_dir():
        raise PolicyError(f"'{path}' is a directory")
    existed = target.exists()
    # resolve() already proved the final path is inside the workspace, so the
    # folders created here are inside it too.
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    verb = "overwrote" if existed else "created"
    return f"{verb} {ws.display(target)} ({len(content.encode())} bytes)"


def replace_in_file(ws, path, old_text, new_text):
    """Exact-text edit. Small models produce broken unified diffs far more often
    than they copy a snippet exactly, so this is the main edit primitive."""
    if not isinstance(old_text, str) or not old_text:
        raise PolicyError("old_text must be a non-empty string")
    _require_text(new_text, "new_text")
    if old_text == new_text:
        raise PolicyError("old_text and new_text are identical; nothing to change")
    target = ws.resolve(path)
    if not target.is_file():
        raise PolicyError(f"'{path}' is not a file")
    if target.stat().st_size > MAX_FILE_BYTES:
        raise PolicyError(f"'{path}' is larger than {MAX_FILE_BYTES} bytes")

    text = target.read_text(errors="replace")
    count = text.count(old_text)
    if count == 0:
        raise PolicyError(
            f"old_text was not found in '{path}'. Read the file again and copy the "
            "exact text, including spaces and line breaks."
        )
    if count > 1:
        raise PolicyError(
            f"old_text matches {count} places in '{path}'. Include more surrounding "
            "lines so it matches exactly one place."
        )
    target.write_text(text.replace(old_text, new_text, 1))
    return f"edited {ws.display(target)} (1 replacement)"


def _existing_file(ws, path):
    """A regular file inside the workspace that may be moved or deleted.

    Symlinks are refused: resolve() follows them, so "delete link.txt" would
    otherwise delete the file the link points to, which is not what was asked.
    """
    target = ws.resolve(path)
    if (ws.root / os.path.normpath(path)).is_symlink():
        raise PolicyError(f"'{path}' is a symlink; symlinks cannot be moved or deleted")
    if not target.is_file():
        raise PolicyError(f"'{path}' is not a file")
    return target


def delete_file(ws, path):
    target = _existing_file(ws, path)
    target.unlink()
    return f"deleted {ws.display(target)}"


def move_file(ws, source, destination):
    src = _existing_file(ws, source)
    dst = ws.resolve(destination)
    if dst.exists():
        raise PolicyError(f"'{destination}' already exists; delete it first if you mean to replace it")
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dst)
    return f"moved {ws.display(src)} -> {ws.display(dst)}"


# --------------------------------------------------------------------------- #
# Check tool (Phase 4b). The model picks a NAME from a fixed list; it never
# supplies a command line. The script behind the name runs in a locked-down
# container (runner.py), never on the host.
# --------------------------------------------------------------------------- #

def run_check(ws, check):
    if check not in runner.ALLOWED_CHECKS:
        raise PolicyError(f"check must be one of: {', '.join(runner.ALLOWED_CHECKS)}")
    try:
        return runner.format_result(runner.run_check(ws.root, check))
    except runner.RunnerError as exc:
        raise PolicyError(str(exc)) from exc


# --------------------------------------------------------------------------- #
# Registry: the allowlist. A tool that is not here does not exist.
# --------------------------------------------------------------------------- #

TOOLS = {
    "list_directory": {
        "fn": list_directory,
        "description": "List files and folders in a directory of the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path relative to the workspace root. Use '.' for the root.",
                }
            },
            "required": ["path"],
        },
    },
    "read_file": {
        "fn": read_file,
        "description": "Read the full text of one file in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to the workspace root.",
                }
            },
            "required": ["path"],
        },
    },
    "search_files": {
        "fn": search_files,
        "description": "Case-insensitive text search across workspace files. Returns file:line: text.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text to search for."},
                "path": {
                    "type": "string",
                    "description": "Directory to search in, relative to the workspace root. Default '.'.",
                },
            },
            "required": ["query"],
        },
    },
    "replace_in_file": {
        "fn": replace_in_file,
        "writes": True,
        "description": (
            "Edit a file by replacing one exact piece of text. old_text must match "
            "the file exactly (spaces and line breaks included) and appear only once. "
            "Keep old_text SHORT: only the line(s) that change, plus a few extra "
            "characters if needed to make it unique. Do not copy whole functions. "
            "Read the file first."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the workspace root."},
                "old_text": {"type": "string", "description": "Shortest exact text from the file that identifies the change, usually one line."},
                "new_text": {"type": "string", "description": "Text to put in its place."},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    "write_file": {
        "fn": write_file,
        "writes": True,
        "description": (
            "Create a new file, or replace a whole file, with the given content. "
            "For small changes to an existing file prefer replace_in_file."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the workspace root."},
                "content": {"type": "string", "description": "The complete new file content."},
            },
            "required": ["path", "content"],
        },
    },
    "move_file": {
        "fn": move_file,
        "writes": True,
        "description": "Move or rename one file inside the workspace. Fails if the destination exists.",
        "parameters": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Current file path, relative to the workspace root."},
                "destination": {"type": "string", "description": "New file path, relative to the workspace root."},
            },
            "required": ["source", "destination"],
        },
    },
    "delete_file": {
        "fn": delete_file,
        "writes": True,
        "description": "Delete one file in the workspace (not folders).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the workspace root."},
            },
            "required": ["path"],
        },
    },
    "run_check": {
        "fn": run_check,
        "description": (
            "Run the project's lint, test or build script in an isolated sandbox "
            "(no network) and get PASSED or FAILED with the output. Run it after "
            "changing code, and fix any failure before giving your final answer."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "check": {"type": "string", "enum": list(runner.ALLOWED_CHECKS),
                          "description": "Which check to run."},
            },
            "required": ["check"],
        },
    },
}


def is_write_tool(name):
    return bool(TOOLS.get(name, {}).get("writes"))


def tool_schemas():
    """Tool definitions in the format Ollama's /api/chat 'tools' field expects."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": spec["description"],
                "parameters": spec["parameters"],
            },
        }
        for name, spec in TOOLS.items()
    ]


def execute_tool(ws, name, arguments):
    """Validate and run one proposed tool call. Returns (status, output_text).

    status is one of:
      "ok"     - ran; output_text is the result
      "denied" - security policy blocked it (counted as a security event)
      "error"  - bad arguments, missing file, etc.
    For "denied" and "error", output_text explains why; the model sees that text.
    """
    spec = TOOLS.get(name)
    if spec is None:
        return "denied", f"ERROR: unknown tool '{name}'. Allowed: {', '.join(TOOLS)}"
    if not isinstance(arguments, dict):
        return "error", "ERROR: tool arguments must be a JSON object"

    allowed_args = set(spec["parameters"]["properties"])
    unexpected = set(arguments) - allowed_args
    if unexpected:
        return "error", f"ERROR: unexpected arguments: {', '.join(sorted(unexpected))}"

    try:
        output = spec["fn"](ws, **arguments)
    except AccessDenied as exc:
        return "denied", f"ERROR: {exc}"
    except PolicyError as exc:
        return "error", f"ERROR: {exc}"
    except TypeError:
        return "error", f"ERROR: missing or invalid arguments for '{name}'"

    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n(output truncated)"
    return "ok", output
