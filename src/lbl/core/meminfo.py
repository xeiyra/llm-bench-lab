"""System-stats primitives (S7 core layer): /proc/meminfo text parsing
and the sysfs DRM device root - shared by services.machine,
placement and runner.telemetry without either package importing
the other."""

from __future__ import annotations

from pathlib import Path

from . import hostos

DRM_ROOT = "/sys/class/drm"


def read_meminfo(proc_root: str | Path = "/proc") -> dict[str, int]:
    """``{proc_root}/meminfo`` parsed; the same keys from the system where there
    is no such folder (Windows). Raises OSError when unreadable."""
    if hostos.lacks_proc(proc_root):
        return hostos.meminfo()
    return parse_meminfo((Path(proc_root) / "meminfo").read_text(encoding="utf-8"))


def parse_meminfo(text: str) -> dict[str, int]:
    """Parse /proc/meminfo text -> {key: value in kB} for numeric lines."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        fields = rest.split()
        if fields and fields[0].isdigit():
            out[key.strip()] = int(fields[0])
    return out
