"""Runner interface (SPEC §5.1): one trial in, one result out.

The queue talks only to this interface; :class:`~lbl.runner.local.LocalRunner`
is the sole implementation. ``on_event`` is a callback ``(event_type, data)``
used for trial-scoped SSE events (``trial.status``, ``trial.progress``,
``trial.log``, ``telemetry``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol


def utcnow() -> str:
    """Timestamp matching the schema default strftime('%Y-%m-%dT%H:%M:%fZ')."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


EventCallback = Callable[[str, dict[str, Any]], None]


@dataclass
class TrialResult:
    """What :meth:`Runner.run_trial` returns; the queue persists nothing extra."""

    trial_id: int
    status: str  # completed | failed | cancelled
    failure_reason: str | None = None
    failure_excerpt: str | None = None
    stage_reached: str | None = None
    command_lines: list[str] = field(default_factory=list)
    exit_codes: dict[str, int] = field(default_factory=dict)
    measurements: list[dict[str, Any]] = field(default_factory=list)


# Shared pipeline types (S6): runner.local's orchestration and
# runner.lifecycle's stage functions both operate on these.
@dataclass
class _Context:
    trial_id: int
    row: dict[str, Any]
    experiment: dict[str, Any]
    build: dict[str, Any] | None
    model: dict[str, Any] | None
    config: dict[str, Any]
    modules: list[str]
    device: str
    model_path: str | None
    command_lines: list[str] = field(default_factory=list)
    server_log_path: Path | None = None


@dataclass
class _StageOutcome:
    status: str = "completed"  # completed | failed | pruned (M5 staged constraints)
    failure_reason: str | None = None
    failure_excerpt: str | None = None
    exit_code: int | None = None
    measurements: list[dict[str, Any]] = field(default_factory=list)
    stage_key: str | None = None  # which stage the exit_code belongs to


class Runner(Protocol):
    async def run_trial(self, trial: dict[str, Any], on_event: EventCallback) -> TrialResult:
        """Run one queued trial to a terminal status under the GPU lock."""
        ...

    def cancel(self, trial_id: int) -> None:
        """Stop a running trial's process group (SIGTERM, then SIGKILL after grace)."""
        ...
