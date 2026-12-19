"""run_command tool with explicit accident containment.

THREAT MODEL — ACCIDENT CONTAINMENT, NOT A SECURITY SANDBOX:
This tool is designed to stop accidental damage from a confused local model (running
shell pipelines, deleting files, hanging forever, flooding context, or pushing to a
remote). It is NOT adversary-resistant. For example, an allowed interpreter such as
`["python", "-c", "..."]` or `["pytest"]` running arbitrary project code can still
write files, spawn processes, or access the network. True isolation requires OS/container
sandboxing (e.g. Docker, bubblewrap), which is deliberately out of scope here.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from codeit.harness.trace import ToolResult
from codeit.tools.workspace import Workspace

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_OUTPUT_CHARS = 8_000

# Minimal environment allowlist: strips API keys, tokens, cloud credentials, etc.
_ENV_ALLOWLIST = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TERM",
    "VIRTUAL_ENV",
    "PYTHONPATH",
)

# Binaries denied outright (destructive ops, network fetchers, shells that bypass shell=False).
_DENIED_BINARIES = frozenset(
    {
        "rm",
        "rmdir",
        "sudo",
        "su",
        "doas",
        "mkfs",
        "dd",
        "fdisk",
        "mount",
        "umount",
        "chmod",
        "chown",
        "kill",
        "killall",
        "pkill",
        "shutdown",
        "reboot",
        "curl",
        "wget",
        "ssh",
        "scp",
        "rsync",
        "nc",
        "ncat",
        "sh",
        "bash",
        "zsh",
        "dash",
        "fish",
    }
)

# Destructive or remote-mutating git subcommands; read-only git (diff/status/log) stays allowed.
_DENIED_GIT_SUBCOMMANDS = frozenset(
    {
        "push",
        "reset",
        "clean",
        "remote",
        "config",
        "gc",
        "prune",
        "rebase",
        "filter-branch",
    }
)


def _scrub_env() -> dict[str, str]:
    env = {k: os.environ[k] for k in _ENV_ALLOWLIST if k in os.environ}
    # Ensure the active venv's bin directory is on PATH so `["pytest", "-q"]` works
    # even when codeit is invoked directly via `.venv/bin/codeit` without activating.
    venv_bin = str(Path(sys.executable).parent)
    path = env.get("PATH", "")
    parts = path.split(os.pathsep) if path else []
    if venv_bin not in parts:
        env["PATH"] = f"{venv_bin}{os.pathsep}{path}" if path else venv_bin
    # Avoid stale .pyc bytecode when an edit and re-test happen within the same second
    # with identical file size (e.g. `a * b` -> `a + b`), and keep __pycache__ out of git.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _check_denied(argv: list[str]) -> str | None:
    if not argv or not argv[0].strip():
        return "argv must be a non-empty list of strings"
    binary = Path(argv[0]).name
    if binary in _DENIED_BINARIES:
        return f"command denied by policy: {binary!r}"
    if binary == "git" and len(argv) > 1 and argv[1] in _DENIED_GIT_SUBCOMMANDS:
        return f"git subcommand denied by policy: 'git {argv[1]}'"
    return None


def run_command(
    workspace: Workspace,
    argv: list[str],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> ToolResult:
    denied = _check_denied(argv)
    if denied is not None:
        return ToolResult(ok=False, output=denied)

    try:
        proc = subprocess.run(
            argv,
            cwd=workspace.root,
            shell=False,
            env=_scrub_env(),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ToolResult(ok=False, output=f"command timed out after {timeout_s:.1f}s")
    except FileNotFoundError:
        return ToolResult(ok=False, output=f"executable not found: {argv[0]!r}")
    except OSError as exc:
        return ToolResult(ok=False, output=f"failed to run {argv[0]!r}: {exc}")

    combined = proc.stdout
    if proc.stderr:
        combined = f"{combined}\n{proc.stderr}" if combined else proc.stderr

    if len(combined) > max_output_chars:
        combined = (
            combined[:max_output_chars] + f"\n... [output truncated at {max_output_chars} chars]"
        )

    header = f"exit_code={proc.returncode}"
    output = f"{header}\n{combined}" if combined else header
    is_pytest = Path(argv[0]).name == "pytest" or (
        len(argv) >= 3 and argv[1] == "-m" and argv[2] == "pytest"
    )
    if proc.returncode == 5 and is_pytest:
        output += (
            "\n(note: pytest exit_code=5 means no test files exist in this repo — "
            "verify with python instead, or emit done if your edit is complete)"
        )
    return ToolResult(ok=(proc.returncode == 0), output=output)
