"""SPEC §5.4 taxonomy contract (lbl/taxonomy.py — the one home).

The stage/failure/status lists are pinned to the SPEC §5.4 values, and the
terminal-fail subset is pinned to its derivation from TERMINAL_STATUSES (D3):
a hand-maintained divergent copy — the drift risk the audit flagged — turns
the derivation test red.
"""

from lbl.taxonomy import FAILURE_REASONS, STAGES, TERMINAL_FAIL_STATUSES, TERMINAL_STATUSES


def test_spec_54_taxonomy_pins():
    assert STAGES == ("preflight", "env", "bench", "server", "teardown", "persist")
    assert TERMINAL_STATUSES == ("completed", "failed", "cancelled", "timeout", "pruned")
    assert FAILURE_REASONS == (
        "precondition_failed", "oom_load", "oom_runtime", "ram_pressure_abort",
        "crash", "hang_timeout", "bad_flag", "server_start_timeout",
        "unsupported_config", "cancelled", "app_restart", "other",
    )


def test_terminal_fail_statuses_derived_from_taxonomy():
    # D3: the pruner/queue fail set is TERMINAL_STATUSES minus "completed",
    # derived — never a hand-maintained copy that can drift.
    assert TERMINAL_FAIL_STATUSES == tuple(
        s for s in TERMINAL_STATUSES if s != "completed")
    assert "completed" not in TERMINAL_FAIL_STATUSES