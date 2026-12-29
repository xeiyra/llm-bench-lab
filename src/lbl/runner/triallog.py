"""Trial log machinery (S6): the capped file writer + batched line splitting
behind the combined trial log (A9: log events batched for SSE ``trial.log``).

Split out of runner.local so the server lifecycle can capture output without
importing the runner module. Behavior unchanged from the local.py classes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

TRUNCATION_MARKER = "\n[lbl: output truncated at {cap_mb} MB]\n"
MB = 1024 * 1024


class _CappedWriter:
    """Append-only file writer with a byte cap; writes the truncation marker
    once and drops everything after it (pipes are always drained)."""

    def __init__(self, path: Path, cap_bytes: float):
        self.path = path
        self.cap_bytes = cap_bytes
        self.written = 0
        self.truncated = False
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a", encoding="utf-8")

    def write(self, text: str) -> None:
        if self.truncated:
            return
        size = len(text.encode("utf-8", "replace"))
        if self.written + size > self.cap_bytes:
            marker = TRUNCATION_MARKER.format(cap_mb=round(self.cap_bytes / MB, 2))
            self._fh.write(marker)
            self.written += len(marker.encode("utf-8"))
            self.truncated = True
            return
        self._fh.write(text)
        self.written += size

    def close(self) -> None:
        self._fh.close()


class _TrialLog:
    """The combined trial log: capped file + line-splitting for batched SSE
    ``trial.log`` events (A9: log events batched)."""

    def __init__(self, path: Path, cap_bytes: float, batched: Callable[[list[str]], None]):
        self.writer = _CappedWriter(path, cap_bytes)
        self._batched = batched
        self._pending = ""
        self._buf: list[str] = []

    def line(self, text: str) -> None:
        self.writer.write(text + "\n")
        self._buf.append(text)

    def chunk(self, text: str) -> None:
        self.writer.write(text)
        self._pending += text
        while "\n" in self._pending:
            line, self._pending = self._pending.split("\n", 1)
            self._buf.append(line)

    def flush(self) -> None:
        if self._pending:
            self._buf.append(self._pending)
            self._pending = ""
        if self._buf:
            lines, self._buf = self._buf, []
            self._batched(lines)

    def close(self) -> None:
        self.flush()
        self.writer.close()
