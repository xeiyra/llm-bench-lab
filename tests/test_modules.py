"""Benchmark-module seam tests (S1, audit finding ST-9): the module registries
align with the canonical name set, create/patch reject unregistered module
names loudly, and a legacy trial carrying an unregistered name runs with a
recorded skip note instead of completing silently with zero measurements.
metric_value leaves cached prefix-cache probe rows out of a trial's value
(plan-simple-mode phase 1)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from lbl.benchmarks import MODULE_NAMES, SERVER_MODULE_ORDER, measurement_row, metric_value
from lbl.main import create_app
from lbl.optimizer.pruning import MODULE_METRICS, validate_staging
from lbl.runner import lifecycle
from m2_support import make_runner, run_trial_sync, seed_env, trial_log_path


def make_client(env):
    return TestClient(create_app(env["config"]))


def test_module_registries_align_with_canonical_names():
    # Drift guard: every name in the canonical order is runnable (its derived
    # registry entry exposes .run), and MODULE_METRICS covers exactly the
    # validation set (server modules + throughput).
    assert set(lifecycle._SERVER_MODULES) == set(SERVER_MODULE_ORDER)
    for name in SERVER_MODULE_ORDER:
        assert callable(getattr(lifecycle._SERVER_MODULES[name], "run", None))
    assert set(MODULE_METRICS) == set(MODULE_NAMES)


def test_validate_staging_rejects_unregistered_module():
    with pytest.raises(ValueError, match="unknown module"):
        validate_staging(["throughput", "bogus"], [])
    # The full registered set passes (concurrency last, per the order rule).
    validate_staging(["throughput", "server_latency", "concurrency"], [])


def test_create_and_patch_reject_unregistered_module(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    response = client.post("/api/experiments", json={
        "name": "bogus-modules", "description": "", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"], "space": {},
        "strategy": {"type": "grid", "count": 1}, "objectives": [],
        "constraints": [], "modules": ["bogus"],
    })
    assert response.status_code == 400
    assert "unknown module" in response.json()["detail"]
    response = client.patch(f"/api/experiments/{env['experiment_id']}",
                            json={"modules": ["bogus"]})
    assert response.status_code == 400
    assert "unknown module" in response.json()["detail"]


def test_legacy_trial_with_unregistered_module_runs_with_note(tmp_path):
    # Tolerate-with-note: a row created before validation still runs; the
    # unregistered name is recorded as a skip, never a silent completion.
    env = seed_env(tmp_path, modules=["bogus"], with_pidfile=True)
    runner = make_runner(env["config"])
    result, events = run_trial_sync(runner, env["trial_id"])
    assert result.status == "completed"
    skipped = [data for kind, data in events
               if kind == "trial.progress" and data.get("module") == "bogus"]
    assert skipped and skipped[0]["skipped"] is True
    log_text = trial_log_path(env["config"], env["trial_id"]).read_text()
    assert "not a registered module" in log_text


def test_metric_value_leaves_out_prefix_cache_rows():
    # plan-simple-mode phase 1: a cached repeat probe is a warm-cache hit; its
    # row must not mix into prompt speed / TTFT medians, and a trial with only
    # cached rows has no cold value at all.
    cold = measurement_row(module="server_latency", metric="pp_tps", context_depth=512,
                           concurrency=None, unit="tok/s", samples=[500.0],
                           samples_source="raw")
    cached = measurement_row(module="server_latency", metric="pp_tps", context_depth=512,
                             concurrency=None, unit="tok/s", samples=[25.0],
                             samples_source="raw", tags={"prefix_cache": True})
    assert metric_value([cold, cached], "pp_tps") == 500.0
    assert metric_value([cached], "pp_tps") is None