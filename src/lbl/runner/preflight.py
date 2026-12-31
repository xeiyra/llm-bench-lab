"""Preflight (SPEC §5.4 step 1, plan-m2 A5): device-free checks + baselines.

Detection ONLY — llama-swap and foreign llama-server/llama-bench are reported
with PID/cmdline and the trial fails ``precondition_failed``; nothing is ever
killed or stopped (a resident llama-swap or llama-server is exactly what this
guards against). Baselines recorded here become
``vram_baseline_mb`` / ``ram_available_baseline_mb`` on the trial row, and the
baseline-return check after the server stage compares against them.

The free-MiB check runs the build's ``llama-bench --list-devices`` (a read-only
invocation, SPEC 0.4 — no model is loaded) by default; tests inject a fake
source (plan-m2 deliverable 11).
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

from ..core import hostos
from ..core.capability import TIMEOUT_S

# Minimum free VRAM (MiB) on the selected device for a trial to start.
MIN_FREE_MB = 512

# Process names that must not hold the device during a trial.
SWAP_NAME = "llama-swap"
FOREIGN_TOOLS = ("llama-server", "llama-bench")

_DEVICE_LINE_RE = re.compile(r"^\s*(\S+):\s.*\((\d+) MiB,\s*(\d+) MiB free\)\s*$")


class PreconditionFailed(Exception):
    """Device not free at preflight; ``offenders`` carry PID/cmdline for the
    API response and the UI banner (never acted on beyond reporting)."""

    def __init__(self, reason: str, offenders: list[dict[str, Any]] | None = None):
        super().__init__(reason)
        self.reason = reason
        self.offenders = offenders or []


def scan_processes(proc_root: str | Path = "/proc") -> list[dict[str, Any]]:
    """Read-only process scan: ``[{pid, cmdline}]`` for every readable process.
    Skips the app's own pid, the processes it started and unreadable/gone pids.
    The parent pid decides: a new child runs before the runner has listed it."""
    out: list[dict[str, Any]] = []
    root = Path(proc_root)
    if hostos.lacks_proc(root):
        return hostos.list_processes((SWAP_NAME, *FOREIGN_TOOLS))
    for entry in sorted(root.iterdir()):
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        cmdline = raw.decode("utf-8", "replace").replace("\x00", " ").strip()
        if cmdline and _parent_pid(entry) != os.getpid():
            out.append({"pid": pid, "cmdline": cmdline})
    return out


def _parent_pid(entry: Path) -> int | None:
    try:
        # "pid (name) state ppid ...": the name can hold spaces and brackets.
        return int((entry / "stat").read_text("utf-8", "replace").rpartition(")")[2].split()[1])
    except (OSError, IndexError, ValueError):
        return None


def _basenames(cmdline: str) -> list[str]:
    return [Path(tok).name for tok in cmdline.split() if tok]


def detect_holders(procs: list[dict[str, Any]], own_pids: set[int] | None = None) -> list[dict[str, Any]]:
    """Offending processes: llama-swap anywhere, plus foreign llama-server /
    llama-bench (``own_pids`` are the lab's own children — never offenders).
    Only the executable (first argv token) is matched: a shell command whose
    arguments mention llama-server (e.g. ``grep llama-server``) is not a holder
    (live-found: it falsely halted the queue mid-run)."""
    own_pids = own_pids or set()
    offenders: list[dict[str, Any]] = []
    for proc in procs:
        names = [proc["name"]] if "name" in proc else _basenames(proc["cmdline"])[:1]
        if SWAP_NAME in names:
            offenders.append({**proc, "kind": SWAP_NAME})
        elif proc["pid"] not in own_pids and any(n in FOREIGN_TOOLS for n in names):
            kind = next(n for n in names if n in FOREIGN_TOOLS)
            offenders.append({**proc, "kind": kind})
    return offenders


def parse_list_devices(text: str) -> dict[str, float]:
    """``--list-devices`` output -> {device name: free MiB}."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        match = _DEVICE_LINE_RE.match(line)
        if match:
            out[match.group(1)] = float(match.group(3))
    return out


def default_free_mb_source(build: dict[str, Any], device: str,
                           timeout_s: int = TIMEOUT_S) -> float | None:
    """Free MiB on ``device`` via the build's ``--list-devices`` (read-only).
    None when the device is absent from the output or the call fails."""
    bench_path = build.get("bench_path")
    if not bench_path:
        return None
    env = None
    lib_dir = build.get("lib_dir")
    if lib_dir:
        env = {**os.environ, **hostos.library_env(lib_dir)}
    try:
        done = subprocess.run(
            [str(bench_path), "--list-devices"],
            capture_output=True, text=True, timeout=timeout_s, check=False,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    free = parse_list_devices(done.stdout + "\n" + done.stderr).get(device)
    return free


def preflight(*, proc_root: str | Path = "/proc", gpu: Any, ram: Any,
              free_mb_source: Callable[[str], float | None], device: str,
              own_pids: set[int] | None = None) -> dict[str, Any]:
    """Full preflight: detect holders, check free MiB, record baselines.

    Raises :class:`PreconditionFailed` with offenders/reason; returns the
    baseline pair for the trial row (telemetry gaps stay None — never failures).
    """
    offenders = detect_holders(scan_processes(proc_root), own_pids)
    if offenders:
        first = offenders[0]
        detail = (f"{len(offenders)} process(es) hold the device; first: "
                  f"PID {first['pid']} ({first['kind']}): {first['cmdline']}")
        raise PreconditionFailed(detail, offenders)
    free = free_mb_source(device)
    if free is None:
        raise PreconditionFailed(f"device {device!r} not listed by --list-devices")
    if free < MIN_FREE_MB:
        raise PreconditionFailed(f"only {free:.0f} MiB free on {device} (min {MIN_FREE_MB} MiB)")
    gpu_read = (gpu.read() or {}) if gpu is not None else {}
    ram_read = (ram.read() or {}) if ram is not None else {}
    return {
        "vram_baseline_mb": gpu_read.get("vram_used_mb"),
        "ram_available_baseline_mb": ram_read.get("ram_available_mb"),
    }