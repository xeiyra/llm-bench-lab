"""Thin repository helpers over the checked-in schema (plan-m1 deliverable 4).

Plain sqlite3 + JSON columns, no ORM (M0 decision). Rows come back as dicts
with JSON columns decoded; ``models.is_moe`` is stored as INTEGER and read
back as ``bool``. Upserts key on ``builds.label`` / ``models.path`` and never
clobber a cached ``models.sha256`` on re-scan (it is only set via the hash
endpoint).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

_BUILD_JSON_COLS = ("devices", "capabilities", "build_flags")
_MODEL_JSON_COLS = ("shard_paths", "sidecar_files", "metadata")
_EXPERIMENT_JSON_COLS = ("model_ids", "space", "strategy", "objectives",
                         "constraints", "modules", "devices", "pareto")
_MACHINE_JSON_COLS = ("driver_info",)
_TRIAL_JSON_COLS = ("config", "command_lines", "env_snapshot", "exit_codes", "placement")

_MachineRow = ("hostname", "cpu", "cpu_cores", "gpu_name", "gpu_pci_id",
               "vram_mb", "ram_mb", "swap_mb", "os", "driver_info")
_BuildRow = ("machine_id", "label", "root_dir", "bin_dir", "lib_dir",
             "server_path", "bench_path", "perplexity_path", "git_commit",
             "backend", "version_string", "devices", "capabilities",
             "capability_hash", "build_flags")
_ModelRow = ("path", "shard_paths", "sidecar_files", "file_size", "arch",
             "quant", "param_count", "is_moe", "n_expert", "n_expert_used",
             "n_ctx_train", "metadata")
# Every mutable experiments column (id/created_at have schema defaults). The
# queue transitions status/started_at/finished_at, so they must be updatable.
# allow_igpu (004): the iGPU exclusion escape hatch, stored INTEGER, read bool.
# error (006): the ask error the queue records; NULL = none, lifted on resume/start.
# n_prompt/n_gen (007): experiment-level bench token defaults; NULL = unset,
# the queue injects them into trial configs and the runner keeps its fallbacks.
_ExperimentRow = ("name", "description", "model_ids", "build_id", "devices",
                  "space", "strategy", "objectives", "constraints", "modules",
                  "repetitions", "judge_policy", "status", "started_at",
                  "finished_at", "allow_igpu", "pareto", "error",
                  "n_prompt", "n_gen")


def _decode(row: sqlite3.Row, json_cols: tuple[str, ...], bool_cols: tuple[str, ...] = ()) -> dict[str, Any]:
    out = {key: row[key] for key in row.keys()}
    for col in json_cols:
        if col in out and isinstance(out[col], str):
            out[col] = json.loads(out[col])
    for col in bool_cols:
        if col in out and out[col] is not None:
            out[col] = bool(out[col])
    return out


def _dumps(value: Any) -> str:
    return json.dumps(value if value is not None else {}, sort_keys=True)


# ---------------------------------------------------------------- machines

def insert_machine(conn: sqlite3.Connection, row: dict[str, Any]) -> int:
    """Append one machine capture (machines are append-only history)."""
    cur = conn.execute(
        f"INSERT INTO machines ({', '.join(_MachineRow)}) VALUES ({', '.join('?' * len(_MachineRow))})",
        tuple(_machine_value(row, col) for col in _MachineRow),
    )
    conn.commit()
    return int(cur.lastrowid)


def _machine_value(row: dict[str, Any], col: str) -> Any:
    value = row.get(col)
    return _dumps(value) if col in _MACHINE_JSON_COLS else value


def list_machines(conn: sqlite3.Connection, limit: int = 50) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM machines ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [_decode(r, _MACHINE_JSON_COLS) for r in rows]


def latest_machine(conn: sqlite3.Connection) -> dict[str, Any] | None:
    rows = list_machines(conn, limit=1)
    return rows[0] if rows else None


# ---------------------------------------------------------------- builds

def upsert_build(conn: sqlite3.Connection, row: dict[str, Any]) -> int:
    """Insert or refresh one build row, keyed by label."""
    placeholders = ", ".join("?" * len(_BuildRow))
    updates = ", ".join(f"{col} = excluded.{col}" for col in _BuildRow if col != "label")
    conn.execute(
        f"INSERT INTO builds ({', '.join(_BuildRow)}) VALUES ({placeholders}) "
        f"ON CONFLICT(label) DO UPDATE SET {updates}, "
        "detected_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
        tuple(_build_value(row, col) for col in _BuildRow),
    )
    conn.commit()
    found = conn.execute("SELECT id FROM builds WHERE label = ?", (row["label"],)).fetchone()
    return int(found["id"])


def _build_value(row: dict[str, Any], col: str) -> Any:
    value = row.get(col)
    if col in _BUILD_JSON_COLS:
        return _dumps(value if value is not None else ([] if col == "devices" else {}))
    return value


def list_builds(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM builds ORDER BY label").fetchall()
    return [_decode(r, _BUILD_JSON_COLS) for r in rows]


def get_build(conn: sqlite3.Connection, build_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM builds WHERE id = ?", (build_id,)).fetchone()
    return _decode(row, _BUILD_JSON_COLS) if row else None


def prune_stale_builds(conn: sqlite3.Connection, engines_dir: str | Path,
                       detected_labels: set[str]) -> tuple[list[str], list[str]]:
    """Delete build rows under ``engines_dir`` that detection did not find.

    Rows outside the scan scope (registered via ``POST /api/builds`` with an
    unrelated ``root_dir``) are untouched. A stale build still referenced by
    an experiment is kept: ``experiments.build_id`` has no cascade, so
    deleting it would leave the experiment dangling. Returns
    ``(pruned_labels, kept_labels)``."""
    engines_resolved = Path(engines_dir).resolve()
    pruned: list[str] = []
    kept: list[str] = []
    for row in conn.execute("SELECT id, label, root_dir FROM builds").fetchall():
        root = row["root_dir"]
        if not root:
            continue
        try:
            in_scope = Path(root).resolve().is_relative_to(engines_resolved)
        except (OSError, ValueError):
            in_scope = False
        if not in_scope or row["label"] in detected_labels:
            continue
        referenced = conn.execute(
            "SELECT 1 FROM experiments WHERE build_id = ? LIMIT 1", (row["id"],)
        ).fetchone()
        if referenced:
            kept.append(row["label"])
        else:
            conn.execute("DELETE FROM builds WHERE id = ?", (row["id"],))
            pruned.append(row["label"])
    conn.commit()
    return pruned, kept


# ---------------------------------------------------------------- models

def upsert_model(conn: sqlite3.Connection, row: dict[str, Any]) -> int:
    """Insert or refresh one model row, keyed by path; keeps a cached sha256."""
    columns = list(_ModelRow)
    placeholders = ", ".join("?" * len(columns))
    updates = ", ".join(f"{col} = excluded.{col}" for col in columns if col != "path")
    conn.execute(
        f"INSERT INTO models ({', '.join(columns)}) VALUES ({placeholders}) "
        f"ON CONFLICT(path) DO UPDATE SET {updates}",
        tuple(_model_value(row, col) for col in columns),
    )
    conn.commit()
    found = conn.execute("SELECT id FROM models WHERE path = ?", (row["path"],)).fetchone()
    return int(found["id"])


def _model_value(row: dict[str, Any], col: str) -> Any:
    value = row.get(col)
    if col in _MODEL_JSON_COLS:
        return _dumps(value if value is not None else ([] if col != "metadata" else {}))
    if col == "is_moe":
        return int(bool(value)) if value is not None else None
    return value


def list_models(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM models ORDER BY path").fetchall()
    return [_decode(r, _MODEL_JSON_COLS, bool_cols=("is_moe",)) for r in rows]


def get_model(conn: sqlite3.Connection, model_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    return _decode(row, _MODEL_JSON_COLS, bool_cols=("is_moe",)) if row else None


def set_model_sha256(conn: sqlite3.Connection, model_id: int, sha256: str) -> None:
    conn.execute("UPDATE models SET sha256 = ? WHERE id = ?", (sha256, model_id))
    conn.commit()


# ---------------------------------------------------------------- experiments

def create_experiment(conn: sqlite3.Connection, row: dict[str, Any]) -> int:
    # NOT NULL scalars the caller need not supply get their schema defaults
    # (JSON columns default via _experiment_value); name stays required.
    row = {"description": "", "repetitions": 1, "judge_policy": "none",
           "status": "created", "allow_igpu": 0, **row}
    columns = list(_ExperimentRow)
    placeholders = ", ".join("?" * len(columns))
    cur = conn.execute(
        f"INSERT INTO experiments ({', '.join(columns)}) VALUES ({placeholders})",
        tuple(_experiment_value(row, col) for col in columns),
    )
    conn.commit()
    return int(cur.lastrowid)


def _experiment_value(row: dict[str, Any], col: str) -> Any:
    value = row.get(col)
    if col == "pareto":
        # 005: NULL when not computed (never "[]": the UI distinguishes
        # "not computed" from an empty front), mirroring trials.placement.
        return json.dumps(value, sort_keys=True) if value is not None else None
    if col in _EXPERIMENT_JSON_COLS:
        return _dumps(value if value is not None else ([] if col not in ("space",) else {}))
    if col == "allow_igpu":
        return int(bool(value)) if value is not None else None
    return value


def update_experiment(conn: sqlite3.Connection, experiment_id: int,
                      fields: dict[str, Any]) -> dict[str, Any] | None:
    """Update the given columns of one experiment; None when the id is unknown."""
    known = [col for col in _ExperimentRow if col in fields]
    if not known:
        return get_experiment(conn, experiment_id)
    assignments = ", ".join(f"{col} = ?" for col in known)
    conn.execute(
        f"UPDATE experiments SET {assignments} WHERE id = ?",
        tuple(_experiment_value(fields, col) for col in known) + (experiment_id,),
    )
    conn.commit()
    return get_experiment(conn, experiment_id)


def get_experiment(conn: sqlite3.Connection, experiment_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
    return _decode(row, _EXPERIMENT_JSON_COLS, bool_cols=("allow_igpu",)) if row else None


def list_experiments(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM experiments ORDER BY id").fetchall()
    return [_decode(r, _EXPERIMENT_JSON_COLS, bool_cols=("allow_igpu",)) for r in rows]


def delete_experiment(conn: sqlite3.Connection, experiment_id: int) -> bool:
    """Delete one experiment with its trials, measurements and resource
    samples. Trials go newest-first: ``rerun_of_trial_id`` self-references the
    trials table and the schema has no ON DELETE CASCADE, so a parent trial
    must not be deleted before its rerun child. False when the id is unknown."""
    trial_ids = [int(r["id"]) for r in conn.execute(
        "SELECT id FROM trials WHERE experiment_id = ? ORDER BY id", (experiment_id,))]
    for tid in trial_ids:
        conn.execute("DELETE FROM measurements WHERE trial_id = ?", (tid,))
        conn.execute("DELETE FROM resource_samples WHERE trial_id = ?", (tid,))
    for tid in reversed(trial_ids):
        conn.execute("DELETE FROM trials WHERE id = ?", (tid,))
    cur = conn.execute("DELETE FROM experiments WHERE id = ?", (experiment_id,))
    conn.commit()
    return cur.rowcount > 0


# ---------------------------------------------------------------- trials

def artifacts_log_path(data_dir: str | Path, trial_id: int) -> Path:
    """Combined trial-log path under data/artifacts/<trial_id>/ (migration 003).

    One home for the deterministic convention, shared by the API log tail, the
    UI trial page and the runner.
    """
    return Path(data_dir) / "artifacts" / str(trial_id) / "trial.log"


# Log paths stay deterministic under data/artifacts/<trial_id>/ (migration
# 003), so only server_log_path is a column; bench output has no column.
_TRIAL_ROW = ("experiment_id", "model_id", "config", "config_hash", "status",
              "failure_reason", "failure_excerpt", "optuna_trial_number",
              "rerun_of_trial_id", "stage_reached", "started_at", "finished_at",
              "command_lines", "env_snapshot", "server_log_path",
              "vram_baseline_mb", "ram_available_baseline_mb", "exit_codes",
              "placement")


def insert_trial(conn: sqlite3.Connection, row: dict[str, Any]) -> int:
    row = {"status": "queued", **row}  # NOT NULL columns with schema defaults
    columns = list(_TRIAL_ROW)
    placeholders = ", ".join("?" * len(columns))
    cur = conn.execute(
        f"INSERT INTO trials ({', '.join(columns)}) VALUES ({placeholders})",
        tuple(_trial_value(row, col) for col in columns),
    )
    conn.commit()
    return int(cur.lastrowid)


def _trial_value(row: dict[str, Any], col: str) -> Any:
    if col == "placement":
        # 004: NULL when not computed (never "{}": the UI distinguishes
        # "not estimated" from an estimate of zeros).
        value = row.get(col)
        return json.dumps(value, sort_keys=True) if value is not None else None
    if col in _TRIAL_JSON_COLS:
        return _dumps(row.get(col) if row.get(col) is not None else
                      ([] if col in ("command_lines",) else {}))
    return row.get(col)


def get_trial(conn: sqlite3.Connection, trial_id: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM trials WHERE id = ?", (trial_id,)).fetchone()
    return _decode(row, _TRIAL_JSON_COLS) if row else None


def list_trials(conn: sqlite3.Connection, experiment_id: int | None = None,
                status: str | None = None, limit: int = 500,
                newest_first: bool = False) -> list[dict[str, Any]]:
    sql = "SELECT * FROM trials"
    clauses: list[str] = []
    args: list[Any] = []
    if experiment_id is not None:
        clauses.append("experiment_id = ?")
        args.append(experiment_id)
    if status is not None:
        clauses.append("status = ?")
        args.append(status)
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id DESC LIMIT ?" if newest_first else " ORDER BY id LIMIT ?"
    args.append(limit)
    rows = conn.execute(sql, tuple(args)).fetchall()
    return [_decode(r, _TRIAL_JSON_COLS) for r in rows]


def completed_by_hash(conn: sqlite3.Connection,
                      experiment_id: int) -> dict[str, int]:
    """config_hash -> trial id for the experiment's completed trials: the
    dedupe map shared by queue enqueue/resume and the bayesian ask loop."""
    return {t["config_hash"]: int(t["id"])
            for t in list_trials(conn, experiment_id=experiment_id)
            if t["status"] == "completed" and t["config_hash"]}


def list_trials_page(conn: sqlite3.Connection, *, experiment_id: int | None = None,
                     status: str | None = None, metric: str | None = None,
                     after_id: int | None = None, limit: int = 50
                     ) -> list[dict[str, Any]]:
    """Cursor-paginated trials (id ASC) for ``GET /api/results`` (M5): the
    cursor is the last returned id; ``metric`` filters via EXISTS on the
    trial's measurement rows. Returns at most ``limit`` rows."""
    sql = "SELECT * FROM trials"
    clauses: list[str] = []
    args: list[Any] = []
    if experiment_id is not None:
        clauses.append("experiment_id = ?")
        args.append(experiment_id)
    if status is not None:
        clauses.append("status = ?")
        args.append(status)
    if metric:
        clauses.append("EXISTS (SELECT 1 FROM measurements m "
                       "WHERE m.trial_id = trials.id AND m.metric = ?)")
        args.append(metric)
    if after_id is not None:
        clauses.append("id > ?")
        args.append(after_id)
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id ASC LIMIT ?"
    args.append(limit)
    rows = conn.execute(sql, tuple(args)).fetchall()
    return [_decode(r, _TRIAL_JSON_COLS) for r in rows]


def update_trial(conn: sqlite3.Connection, trial_id: int, fields: dict[str, Any]) -> dict[str, Any] | None:
    """Update the given columns of one trial; None when the id is unknown."""
    known = [col for col in _TRIAL_ROW if col in fields]
    if not known:
        return get_trial(conn, trial_id)
    assignments = ", ".join(f"{col} = ?" for col in known)
    conn.execute(
        f"UPDATE trials SET {assignments} WHERE id = ?",
        tuple(_trial_value(fields, col) for col in known) + (trial_id,),
    )
    conn.commit()
    return get_trial(conn, trial_id)


def recover_running_trials(conn: sqlite3.Connection) -> list[int]:
    """Startup recovery (SPEC 5.4): trials left in a live status by a dead app
    become failed(app_restart). Returns the recovered trial ids."""
    rows = conn.execute(
        "SELECT id FROM trials WHERE status IN ('starting', 'warmup', 'running')"
    ).fetchall()
    ids = [int(r["id"]) for r in rows]
    if ids:
        placeholders = ", ".join("?" * len(ids))
        conn.execute(
            f"UPDATE trials SET status = 'failed', failure_reason = 'app_restart', "
            f"finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
            f"WHERE id IN ({placeholders})",
            tuple(ids),
        )
        conn.commit()
    return ids


def count_active_trials(conn: sqlite3.Connection, experiment_id: int) -> int:
    row = conn.execute(
        "SELECT COUNT(*) AS n FROM trials WHERE experiment_id = ? "
        "AND status IN ('queued', 'starting', 'warmup', 'running')",
        (experiment_id,),
    ).fetchone()
    return int(row["n"])


def cancel_experiment_trials(conn: sqlite3.Connection, experiment_id: int) -> list[int]:
    """Mark queued trials of one experiment cancelled; running ones are handled
    by the runner. Returns the ids marked."""
    rows = conn.execute(
        "SELECT id FROM trials WHERE experiment_id = ? AND status = 'queued'",
        (experiment_id,),
    ).fetchall()
    ids = [int(r["id"]) for r in rows]
    if ids:
        placeholders = ", ".join("?" * len(ids))
        conn.execute(
            f"UPDATE trials SET status = 'cancelled', "
            f"finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id IN ({placeholders})",
            tuple(ids),
        )
        conn.commit()
    return ids


def latest_precondition_banner(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """Most recent precondition_failed trial -> {trial_id, detail} for the UI
    banner (SPEC 5.4 step 1: offending PID/cmdline shown, never acted on)."""
    for trial in list_trials(conn, limit=200, newest_first=True):
        if trial["failure_reason"] == "precondition_failed":
            return {"trial_id": trial["id"], "detail": trial["failure_excerpt"]}
    return None


# ---------------------------------------------------------------- measurements

_MEASUREMENT_ROW = ("trial_id", "module", "metric", "context_depth", "concurrency",
                    "unit", "samples", "samples_source", "n", "mean", "median",
                    "stddev", "min", "max", "tags")


def insert_measurement(conn: sqlite3.Connection, row: dict[str, Any]) -> int:
    placeholders = ", ".join("?" * len(_MEASUREMENT_ROW))
    values = tuple(
        _dumps(row.get(col)) if col in ("samples", "tags") else row.get(col)
        for col in _MEASUREMENT_ROW
    )
    cur = conn.execute(
        f"INSERT INTO measurements ({', '.join(_MEASUREMENT_ROW)}) VALUES ({placeholders})",
        values,
    )
    conn.commit()
    return int(cur.lastrowid)


def list_measurements(conn: sqlite3.Connection, trial_id: int) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM measurements WHERE trial_id = ? ORDER BY id", (trial_id,)
    ).fetchall()
    return [_decode(r, ("samples", "tags")) for r in rows]


# ---------------------------------------------------------------- resource samples

_RESOURCE_ROW = ("trial_id", "t_offset_ms", "phase", "vram_used_mb", "vram_free_mb",
                 "ram_available_mb", "child_rss_mb", "child_swap_mb", "gpu_util_pct",
                 "gpu_clock_mhz", "mem_clock_mhz", "power_w", "temp_edge_c",
                 "temp_junction_c", "fan_rpm")


def insert_resource_samples(conn: sqlite3.Connection, samples: list[dict[str, Any]]) -> int:
    """Bulk-insert telemetry samples (2 Hz per trial; one transaction per flush)."""
    if not samples:
        return 0
    placeholders = ", ".join("?" * len(_RESOURCE_ROW))
    conn.executemany(
        f"INSERT INTO resource_samples ({', '.join(_RESOURCE_ROW)}) VALUES ({placeholders})",
        [tuple(s.get(col) for col in _RESOURCE_ROW) for s in samples],
    )
    conn.commit()
    return len(samples)


# Practical cap for "all samples of a trial": telemetry runs at ~2 Hz, so even a
# multi-hour trial stays far below this. Callers that want the whole series pass
# this instead of the default page limit.
RESOURCE_SAMPLE_CAP = 100_000


def list_resource_samples(conn: sqlite3.Connection, trial_id: int,
                          limit: int = 100) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM resource_samples WHERE trial_id = ? ORDER BY id DESC LIMIT ?",
        (trial_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------- settings

def get_setting(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    if row is None:
        return default
    try:
        return json.loads(row["value"])
    except json.JSONDecodeError:
        return default


def set_setting(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, json.dumps(value)),
    )
    conn.commit()


def list_settings(conn: sqlite3.Connection) -> dict[str, Any]:
    rows = conn.execute("SELECT key, value FROM settings ORDER BY key").fetchall()
    out: dict[str, Any] = {}
    for row in rows:
        try:
            out[row["key"]] = json.loads(row["value"])
        except json.JSONDecodeError:
            out[row["key"]] = row["value"]
    return out