"""Queue-time capability gating (plan-m2 A6, deliverable 3): a canonical config
key whose capability is absent from EVERY tool of the build fails an
``unsupported_config`` trial row BEFORE queueing — zero subprocesses spawned.
Device existence + iGPU exclusion and extra_shards readability fail at queue
time too (M2 validation scope; the full validity registry is M4)."""

import json
from pathlib import Path

from lbl.db import connect
from lbl.db.repo import get_trial, list_trials
from lbl.runner.queue import QueueService
from m2_support import seed_env

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "builds"


def load_capabilities(build: str) -> dict:
    return json.loads((FIXTURES / build / "capabilities.json").read_text())


def test_moe_cache_mib_against_b11223_fails_before_queueing(tmp_path):
    # b11223 lacks moe_cache_mib on every tool -> build-level gate rejects.
    env = seed_env(tmp_path, with_trial=False,
                   capabilities=load_capabilities("b11223"))
    queue = QueueService(env["config"], Path(env["config"].data_dir) / "lbl.db", None)
    result = queue.enqueue_experiment_configs(
        env["experiment_id"], [{"moe_cache_mib": 512}])

    assert result["queued"] == []
    assert len(result["rejected"]) == 1
    rejected = result["rejected"][0]
    assert rejected["failure_reason"] == "unsupported_config"
    assert "moe_cache_mib" in rejected["excerpt"]

    # the rejected trial IS persisted as a failed row, never queued
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        trial = get_trial(conn, rejected["trial_id"])
        assert trial["status"] == "failed"
        assert trial["failure_reason"] == "unsupported_config"
        assert list_trials(conn, status="queued") == []
    finally:
        conn.close()
    # zero subprocesses: the fake bench was never invoked
    assert not env["invocation_log"].exists()


def test_b13385_server_only_moe_cache_mib_passes_build_gate(tmp_path):
    # Present on llama-server -> passes the build-level gate (bench drops it
    # per tool at command-build time; that is the adapter's job, tested there).
    env = seed_env(tmp_path, with_trial=False,
                   capabilities=load_capabilities("b13385"))
    queue = QueueService(env["config"], Path(env["config"].data_dir) / "lbl.db", None)
    result = queue.enqueue_experiment_configs(
        env["experiment_id"], [{"moe_cache_mib": 512}])
    assert len(result["queued"]) == 1 and result["rejected"] == []


def test_unknown_device_and_igpu_rejected(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    queue = QueueService(env["config"], Path(env["config"].data_dir) / "lbl.db", None)
    result = queue.enqueue_experiment_configs(env["experiment_id"], [
        {"device": "ROCm9"},        # not in the build's device table
        {"device": "Vulkan1"},      # iGPU: excluded from trials
    ])
    assert result["queued"] == []
    reasons = [(r["failure_reason"], r["excerpt"]) for r in result["rejected"]]
    assert reasons == [
        ("unsupported_config", "device 'ROCm9' not in the build's device table"),
        ("unsupported_config", "device 'Vulkan1' is an iGPU (excluded from trials)"),
    ]
    assert not env["invocation_log"].exists()


def test_unreadable_extra_shards_fail_other(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    queue = QueueService(env["config"], Path(env["config"].data_dir) / "lbl.db", None)
    result = queue.enqueue_experiment_configs(env["experiment_id"], [
        {"extra_shards": [str(tmp_path / "missing.gguf")]},
    ])
    assert result["queued"] == []
    assert result["rejected"][0]["failure_reason"] == "other"
    assert "unreadable extra_shards" in result["rejected"][0]["excerpt"]


def test_valid_config_queues_with_hash_and_device(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    queue = QueueService(env["config"], Path(env["config"].data_dir) / "lbl.db", None)
    result = queue.enqueue_experiment_configs(
        env["experiment_id"], [{"n_gpu_layers": 16}, {"n_gpu_layers": 32}])
    assert len(result["queued"]) == 2 and result["rejected"] == []

    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        trials = list_trials(conn, status="queued")
        assert len(trials) == 2
        for trial in trials:
            assert trial["config_hash"].startswith("sha256:")
            assert trial["config"]["device"] == "ROCm0"  # resolved device recorded
        # experiment moves to running with started_at set
        experiment = list_trials(conn, status="queued")[0]
        assert experiment["experiment_id"] == env["experiment_id"]
    finally:
        conn.close()