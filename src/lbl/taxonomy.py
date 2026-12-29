"""SPEC §5.4 trial taxonomy — the closed stage, failure-reason and status
lists, plus the derived terminal-fail subset the pruner and queue share.

Dependency-free leaf (no imports): the runner, the bayesian pruner and the
queue all read this one home, so the lists cannot drift. TERMINAL_FAIL_STATUSES
is derived from TERMINAL_STATUSES (D3), never a hand-maintained copy — the
divergent-subset drift risk the audit flagged in optimizer/bayesian.py.
"""

from __future__ import annotations

# Stage names recorded on trials.stage_reached (SPEC §5.4, strictly sequential).
STAGES = ("preflight", "env", "bench", "server", "teardown", "persist")

# Failure taxonomy (SPEC §5.4). Fixed list; the excerpt carries the detail.
FAILURE_REASONS = (
    "precondition_failed",
    "oom_load",
    "oom_runtime",
    "ram_pressure_abort",
    "crash",
    "hang_timeout",
    "bad_flag",
    "server_start_timeout",
    "unsupported_config",
    "cancelled",
    "app_restart",
    "other",
)

# Terminal trial statuses (subset of the schema's status column).
TERMINAL_STATUSES = ("completed", "failed", "cancelled", "timeout", "pruned")

# The terminal statuses that count as failures (max-failures pause / pruning):
# the taxonomy minus "completed". Derived, so it cannot drift from above.
TERMINAL_FAIL_STATUSES = tuple(s for s in TERMINAL_STATUSES if s != "completed")

# Failure reasons a blind resume may retry: the trial produced no measurement
# (interrupted by an app restart, or blocked by a busy GPU at preflight). A
# cancelled trial (status "cancelled") is retryable too. Config-level failures
# (oom, crash, bad_flag, ...) need a config fix, not a retry, so resume leaves
# them failed. Shared by the queue's resume and the beginner retry affordance
# (services.results) so the two cannot drift.
RETRYABLE_FAILURE_REASONS = ("app_restart", "precondition_failed")