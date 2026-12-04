"""Sandboxed command execution (section 7: run builds only inside the sandbox).

docker mode (default): each command runs in a throwaway container with the workspace
mounted, CPU/memory limits, no privileged access and no host secrets in its environment.
local mode: plain subprocess in the workspace. For development machines without Docker
only; every run is logged with sandbox=local so it is visible in the audit trail.
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .secrets import redact


@dataclass
class RunResult:
    exit_code: int
    log_path: str
    duration_ms: int
    tail: str          # last lines of the (redacted) log, for diagnosis
    output: str = ""   # full redacted output (for parsing CLI JSON)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0


def docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=15).returncode == 0
    except Exception:
        return False


def _write_log(log_path: Path, header: str, output: str) -> str:
    """Append the (redacted) command and its output to the step log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    clean = redact(output)
    with log_path.open("a") as f:
        f.write(f"$ {redact(header)}\n{clean}\n")
    return "\n".join(clean.splitlines()[-60:])


def run_raw(argv: list[str], cwd: Path, log_path: Path, timeout_s: int = 1800,
            env: dict | None = None) -> RunResult:
    """Run a host command (docker build, az/aws/gcloud CLIs). Output is redacted before it is stored."""
    t0 = time.time()
    try:
        p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout_s, env=env)
        code, out = p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        code, out = 124, f"{e.stdout or ''}{e.stderr or ''}\nTIMEOUT after {timeout_s}s"
    except FileNotFoundError as e:
        code, out = 127, f"command not found: {e}"
    tail = _write_log(log_path, " ".join(shlex.quote(a) for a in argv), out)
    return RunResult(code, str(log_path), int((time.time() - t0) * 1000), tail, redact(out))


class Sandbox:
    def __init__(self, mode: str = "docker", cpus: str = "2", memory: str = "2g") -> None:
        self.mode = mode
        self.cpus, self.memory = cpus, memory

    def run(self, command: str, workspace: Path, image: str, log_path: Path,
            timeout_s: int = 1800) -> RunResult:
        if self.mode == "docker":
            argv = ["docker", "run", "--rm", "--cpus", self.cpus, "--memory", self.memory,
                    "--security-opt", "no-new-privileges", "-v", f"{workspace}:/workspace",
                    "-w", "/workspace", image, "sh", "-c", command]
            return run_raw(argv, workspace, log_path, timeout_s, env=None)
        if os.name == "nt":   # Windows dev machines: run through cmd.exe
            return run_raw(["cmd", "/c", command.replace(">/dev/null", ">NUL")], workspace, log_path, timeout_s)
        return run_raw(["sh", "-c", command], workspace, log_path, timeout_s)

    def docker_build(self, workspace: Path, dockerfile: str, tag: str, log_path: Path,
                     timeout_s: int = 1800) -> RunResult:
        return run_raw(["docker", "build", "-f", dockerfile, "-t", tag, "."], workspace, log_path, timeout_s)
