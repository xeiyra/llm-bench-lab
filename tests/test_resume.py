"""Resume/rerun semantics tests (plan-m4 A5, extended): completed configs are
skipped by config_hash; cancelled trials and failed trials with a retryable
reason (taxonomy.RETRYABLE_FAILURE_REASONS: app_restart, precondition_failed)
re-queue; explicit rerun creates a NEW trial with ``rerun_of_trial_id``.
Offline, no worker, no subprocesses."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from lbl.db import connect
from lbl.db.repo import (
    get_experiment,
    get_trial,
    insert_trial,
    update_experiment,
    update_trial,
)
from lbl.main import create_app
from lbl.runner.queue import QueueService
from m2_support import seed_env


def make_queue(env) -> QueueService:
    db_path = Path(env["config"].data_dir) / "lbl.db"
    # Minimal runner stub: resume()/state_dict() only need gpu_lock.
    runner = SimpleNamespace(gpu_lock=SimpleNamespace(
        available=lambda: True, holder=None))
    return QueueService(env["config"], db_path, runner=runner, events=None)


def _trial(conn, env, **fields) -> int:
    row = {
        "experiment_id": env["experiment_id"], "model_id": env["model_id"],
        "config": {"device": "ROCm0", "modules": ["throughput"]},
    }
    row.update(fields)
    return insert_trial(conn, row)


def test_resume_requeues_retryable_and_cancelled_only(tmp_path):
    """Resume re-queues cancelled trials and ``failed`` trials whose reason is
    in ``taxonomy.RETRYABLE_FAILURE_REASONS`` (app_restart, precondition_failed
    — the busy-GPU halt the beginner retry needs). Config-level failures (oom)
    stay failed: they need a config fix, not a retry."""
    env = seed_env(tmp_path)  # queued trial A exists
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        done = _trial(conn, env, status="completed", config_hash="h-done")
        restart = _trial(conn, env, status="failed", failure_reason="app_restart",
                         config_hash="h-restart")
        precondition = _trial(conn, env, status="failed",
                              failure_reason="precondition_failed",
                              config_hash="h-precond")
        cancelled = _trial(conn, env, status="cancelled", config_hash="h-cancel")
        oom = _trial(conn, env, status="failed", failure_reason="oom",
                     config_hash="h-oom")
    finally:
        conn.close()

    result = make_queue(env).resume_experiment(env["experiment_id"])
    assert sorted(result["requeued"]) == sorted([restart, precondition, cancelled])
    assert result["skipped"] == []

    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        assert get_trial(conn, restart)["status"] == "queued"
        assert get_trial(conn, precondition)["status"] == "queued"
        assert get_trial(conn, cancelled)["status"] == "queued"
        # Completed stays completed; a config-level failure stays failed;
        # the already-queued trial is untouched.
        assert get_trial(conn, done)["status"] == "completed"
        assert get_trial(conn, oom)["status"] == "failed"
        assert get_trial(conn, oom)["failure_reason"] == "oom"
        assert get_trial(conn, env["trial_id"])["status"] == "queued"
    finally:
        conn.close()


def test_resume_skips_failed_trial_whose_config_completed(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        done = _trial(conn, env, status="completed", config_hash="h-shared")
        twin = _trial(conn, env, status="failed", failure_reason="app_restart",
                      config_hash="h-shared")
    finally:
        conn.close()

    result = make_queue(env).resume_experiment(env["experiment_id"])
    assert result["requeued"] == []
    assert result["skipped"] == [done]  # the completed trial id, not re-queued
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        assert get_trial(conn, twin)["status"] == "failed"  # untouched
    finally:
        conn.close()


def test_resume_moves_experiment_to_running(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        update_experiment(conn, env["experiment_id"], {"status": "paused"})
        _trial(conn, env, status="cancelled", config_hash="h-c")
    finally:
        conn.close()

    make_queue(env).resume_experiment(env["experiment_id"])
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        assert get_experiment(conn, env["experiment_id"])["status"] == "running"
    finally:
        conn.close()


def test_app_restart_recovery_then_resume_via_api(tmp_path):
    # A5 end to end: a trial left "running" by a dead app becomes
    # failed(app_restart) at startup recovery, then resume re-queues it.
    env = seed_env(tmp_path)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        update_trial(conn, env["trial_id"], {"status": "running"})
    finally:
        conn.close()

    client = TestClient(create_app(env["config"]))  # create_app runs recovery
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        assert get_trial(conn, env["trial_id"])["failure_reason"] == "app_restart"
    finally:
        conn.close()

    response = client.post(f"/api/experiments/{env['experiment_id']}/resume")
    assert response.status_code == 200
    body = response.json()
    assert body["requeued"] == [env["trial_id"]]
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        assert get_trial(conn, env["trial_id"])["status"] == "queued"
    finally:
        conn.close()


def test_resume_unknown_experiment_404(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = TestClient(create_app(env["config"]))
    assert client.post("/api/experiments/99999/resume").status_code == 404


def test_rerun_creates_new_trial_bypassing_dedupe(tmp_path):
    env = seed_env(tmp_path)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        update_trial(conn, env["trial_id"], {
            "status": "completed", "config_hash": "h-rerun",
            "placement": {"vram_peak_mb": 1.0, "ram_peak_mb": 2.0},
        })
    finally:
        conn.close()
    client = TestClient(create_app(env["config"]))

    response = client.post(f"/api/trials/{env['trial_id']}/rerun")
    assert response.status_code == 200
    body = response.json()
    new_id = body["trial_id"]
    assert body["rerun_of_trial_id"] == env["trial_id"]
    assert body["status"] == "queued"

    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        new_trial = get_trial(conn, new_id)
        assert new_trial["rerun_of_trial_id"] == env["trial_id"]
        assert new_trial["config_hash"] == "h-rerun"  # same config_hash
        assert new_trial["placement"] == {"vram_peak_mb": 1.0, "ram_peak_mb": 2.0}
        assert new_trial["status"] == "queued"
        # The original stays completed.
        assert get_trial(conn, env["trial_id"])["status"] == "completed"
    finally:
        conn.close()
    assert client.post("/api/trials/99999/rerun").status_code == 404


def test_enqueue_skips_completed_config_hash(tmp_path):
    # A5 dedupe: re-starting with a completed config queues nothing new.
    env = seed_env(tmp_path, with_trial=False)
    queue = make_queue(env)
    configs = [{"n_cpu_moe": 8}]
    first = queue.enqueue_experiment_configs(env["experiment_id"], configs)
    assert len(first["queued"]) == 1
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        update_trial(conn, first["queued"][0], {"status": "completed"})
    finally:
        conn.close()

    second = queue.enqueue_experiment_configs(env["experiment_id"], configs)
    assert second["queued"] == []
    assert second["skipped"] == [first["queued"][0]]
    assert second["rejected"] == []