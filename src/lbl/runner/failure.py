"""Failure classification over the capped stderr digest (SPEC §5.4 taxonomy).

Pure: no IO, no process state — the needles and the classifier match against
digest text, and the digest is the capped stderr capture they read (SPEC:
output capture cap, default 2 MB). Split out of runner.local (S6): the runner
module keeps orchestration; classification is a leaf both stages and the
batcher import.
"""

from __future__ import annotations

# Failure-classification needles over the stderr digest (P12; excerpts carry
# the detail). Deliberately specific: bare "oom" would match "room"/"zoom".
OOM_NEEDLES = ("out of memory", "cannot allocate memory", "failed to allocate",
               "std::bad_alloc", "ggml_cuda_hmalloc")
BAD_FLAG_NEEDLES = ("unknown argument", "invalid argument", "invalid value",
                    "unrecognized option", "invalid literal")


def classify_failure(exit_code: int, digest_text: str, *, healthy: bool = False) -> str | None:
    """SPEC §5.4 taxonomy from exit code + stderr digest. None = not a failure."""
    text = digest_text.lower()
    if any(needle in text for needle in OOM_NEEDLES):
        return "oom_runtime" if healthy else "oom_load"
    if any(needle in text for needle in BAD_FLAG_NEEDLES):
        return "bad_flag"
    if exit_code == 0:
        return None
    return "crash"


class _StderrDigest:
    """Capped stderr capture for failure classification and the excerpt
    (SPEC: output capture cap, default 2 MB)."""

    def __init__(self, cap_bytes: int):
        self.cap_bytes = cap_bytes
        self._parts: list[str] = []
        self._size = 0

    def add(self, text: str) -> None:
        if self._size >= self.cap_bytes:
            return
        take = text[: self.cap_bytes - self._size]
        self._parts.append(take)
        self._size += len(take.encode("utf-8", "replace"))

    @property
    def text(self) -> str:
        return "".join(self._parts)

    def tail(self, limit: int = 2000) -> str:
        return self.text[-limit:]