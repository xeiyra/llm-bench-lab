"""GPU lock (SPEC §5.4): a file lock on ``data/gpu.lock``, held for a
trial's duration (flock; its Windows counterpart is in ``core/hostos.py``).

The system releases it when the holding process dies, so a crashed app
never wedges the queue. The holder identity is tracked in-process (the app is
single-process, SPEC §2.1) and exposed via ``/api/system/status``.

The companion pidfile (``data/app.pid``) exists for crash forensics: startup
cleanup verifies the recorded pid's cmdline before touching anything and NEVER
kills — a stale pidfile whose cmdline does not match is unlinked, not acted on
(plan-m2 A11).
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from ..core import hostos


class GpuLock:
    """One flock-protected GPU slot. ``acquire`` blocks until free (run in a
    thread so the event loop stays responsive)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fd: int | None = None
        self._holder: dict[str, Any] | None = None

    @property
    def holder(self) -> dict[str, Any] | None:
        return self._holder

    async def acquire(self, holder: dict[str, Any]) -> None:
        """Block until the lock is free, then claim it with ``holder`` info."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            await asyncio.to_thread(hostos.lock_file, fd, blocking=True)
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        self._holder = holder

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            hostos.unlock_file(self._fd)
        finally:
            os.close(self._fd)
            self._fd = None
            self._holder = None

    def try_acquire(self, holder: dict[str, Any]) -> bool:
        """Non-blocking claim; False when someone else holds the lock."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            hostos.lock_file(fd, blocking=False)
        except OSError:
            os.close(fd)
            return False
        self._fd = fd
        self._holder = holder
        return True

    def available(self) -> bool:
        """Whether the lock is free right now (probe from a second fd)."""
        if not self.path.exists():
            return True
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            hostos.lock_file(fd, blocking=False)
            return True
        except OSError:
            return False
        finally:
            os.close(fd)


def read_pidfile(path: str | Path) -> int | None:
    try:
        return int(Path(path).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def cmdline_of(pid: int, proc_root: str | Path = "/proc") -> str:
    """Read one process cmdline (read-only); empty string when unreadable."""
    try:
        raw = Path(proc_root, str(pid), "cmdline").read_bytes()
    except OSError:
        return hostos.process_cmdline(pid) if hostos.lacks_proc(proc_root) else ""
    return raw.decode("utf-8", "replace").replace("\x00", " ").strip()


def cleanup_stale_pidfile(path: str | Path, proc_root: str | Path = "/proc",
                          marker: str = "lbl") -> dict[str, Any]:
    """Startup pidfile cleanup (SPEC §5.4, plan-m2 A11).

    Never kills anything: a pidfile whose pid is dead, or whose cmdline does not
    carry ``marker``, is stale and unlinked. A live matching pid (another lab
    instance) is left alone and reported."""
    path = Path(path)
    result: dict[str, Any] = {"existed": path.exists(), "pid": None,
                              "action": "none", "killed": False}
    pid = read_pidfile(path)
    result["pid"] = pid
    if pid is None:
        if result["existed"]:
            path.unlink(missing_ok=True)
            result["action"] = "unlinked (unreadable pid)"
        return result
    cmdline = cmdline_of(pid, proc_root)
    if pid == os.getpid():
        result["action"] = "kept (self)"
        return result
    if cmdline and marker in cmdline:
        result["action"] = "kept (live instance)"
        return result
    path.unlink(missing_ok=True)
    result["action"] = "unlinked (stale: dead pid or cmdline mismatch)"
    return result


def write_pidfile(path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{os.getpid()}\n", encoding="utf-8")
