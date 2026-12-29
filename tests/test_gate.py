"""Gate module tests (S2 deepening, audit finding ST-1): device resolution
cascade, mtp_layers_of, config_hash canonicality, the M2 chain's pinned
excerpts (incl. the no-double-report early exit), budgets via
resolve_budgets, and a queue drift pin — the stored trial config_hash matches
an INDEPENDENTLY computed llamacpp.config_hash (not via gate, else the pin
would be tautological)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fakes import MEMINFO_FIXTURE
from lbl import gate, llamacpp
from lbl.api.experiments import _insert_rerun
from lbl.db import connect
from lbl.db.repo import (
    create_experiment,
    get_build,
    get_experiment,
    get_model,
    get_trial,
)
from lbl.optimizer.bayesian import BayesianManager
from lbl.runner.queue import QueueService
from m2_support import DEVICE_TABLE, full_capabilities, make_test_config, seed_env


def make_bundle(tmp_path, *, capabilities=None, devices=None, model=None,
                allow_igpu=False):
    config = make_test_config(tmp_path)
    build = {
        "devices": DEVICE_TABLE if devices is None else devices,
        "capabilities": full_capabilities() if capabilities is None else capabilities,
    }
    return gate.build_bundle(config, build=build, build_id=1, model=model,
                             modules=["throughput"], devices=["ROCm0"],
                             allow_igpu=allow_igpu, strategy={})


def test_resolve_device_cascade():
    # config's own device wins, then the experiment's first, then the app default
    assert gate.resolve_device({"device": "Vulkan1"}, ["ROCm0"],
                               ["Default0"]) == "Vulkan1"
    assert gate.resolve_device({}, ["ROCm0"], ["Default0"]) == "ROCm0"
    assert gate.resolve_device({}, [], ["Default0"]) == "Default0"
    assert gate.resolve_device({}, None, ["Default0"]) == "Default0"


def test_mtp_layers_of_reads_cached_facts():
    assert gate.mtp_layers_of({"metadata": {"facts": {"mtp_layers": 4}}}) == 4
    assert gate.mtp_layers_of({"metadata": {}}) is None
    assert gate.mtp_layers_of(None) is None


def test_config_hash_is_the_llamacpp_canonical_hash():
    # gate.config_hash must stay a thin wrapper: identical to calling
    # llamacpp.config_hash directly (the dedupe key's single definition).
    model = {"id": 7, "sha256": "abc123"}
    expected = llamacpp.config_hash(model_id=7, model_sha256="abc123",
                                    build_id=3, config={"n_ctx": 512},
                                    modules=["throughput"])
    assert gate.config_hash(model, 3, {"n_ctx": 512}, ["throughput"]) == expected
    assert gate.config_hash(None, None, {}, []) == llamacpp.config_hash(
        model_id=None, model_sha256=None, build_id=None, config={}, modules=[])


def test_m2_capability_excerpt_and_early_exit(tmp_path):
    bundle = make_bundle(tmp_path, capabilities={})
    result = gate.gate_config({"moe_cache_mib": 1024}, bundle)
    assert len(result.violations) == 1
    assert result.violations[0]["rule"] == "build_capability"
    assert result.violations[0]["failure_reason"] == "unsupported_config"
    assert result.violations[0]["excerpt"] == "build lacks: moe_cache_mib"


def test_m2_device_excerpt_without_double_report(tmp_path):
    # The registry's device_valid rule must NOT also fire: M2 early-exits.
    bundle = make_bundle(tmp_path)
    result = gate.gate_config({"device": "ROCm9"}, bundle)
    assert len(result.violations) == 1
    assert result.violations[0]["rule"] == "device_valid"
    assert result.violations[0]["failure_reason"] == "unsupported_config"
    assert result.violations[0]["excerpt"] == \
        "device 'ROCm9' not in the build's device table"


def test_m2_igpu_exclusion_and_allow_igpu(tmp_path):
    bundle = make_bundle(tmp_path)
    result = gate.gate_config({"device": "Vulkan1"}, bundle)
    assert result.violations[0]["excerpt"] == \
        "device 'Vulkan1' is an iGPU (excluded from trials)"
    allowed = make_bundle(tmp_path, allow_igpu=True)
    result = gate.gate_config({"device": "Vulkan1"}, allowed)
    assert not any("iGPU" in v["excerpt"] for v in result.violations)


def test_m2_extra_shards_excerpt(tmp_path):
    bundle = make_bundle(tmp_path)
    result = gate.gate_config({"extra_shards": [str(tmp_path / "gone.gguf")]},
                              bundle)
    assert result.violations[0]["rule"] == "extra_shards_readable"
    assert result.violations[0]["failure_reason"] == "other"
    assert result.violations[0]["excerpt"].startswith("unreadable extra_shards:")


def test_budgets_via_resolve_budgets(tmp_path):
    config = make_test_config(tmp_path)
    (Path(config.proc_root) / "meminfo").write_text(MEMINFO_FIXTURE)
    bundle = gate.build_bundle(config, build={
        "devices": DEVICE_TABLE, "capabilities": full_capabilities()},
        build_id=1, model=None, modules=["throughput"], devices=["ROCm0"],
        allow_igpu=False, strategy={})
    result = gate.gate_config({}, bundle)
    assert result.budgets == {
        "vram_budget_mb": 16368 - 512,          # ROCm0 vram - vram_reserve_mb
        "ram_budget_mb": 31935772 // 1024 - 6144,  # MemTotal MiB - ram_reserve_mb
    }
    # No vram_mb on the device entry -> budgets unavailable (rule skips).
    no_vram = gate.build_bundle(config, build={
        "devices": [{"device": "ROCm0"}], "capabilities": full_capabilities()},
        build_id=1, model=None, modules=["throughput"], devices=["ROCm0"],
        allow_igpu=False, strategy={})
    assert gate.gate_config({}, no_vram).budgets is None


def test_valid_config_gate_result(tmp_path):
    bundle = make_bundle(tmp_path)
    result = gate.gate_config({}, bundle)
    assert result.violations == []
    assert result.device == "ROCm0"
    assert result.placement is None  # no model header in the bundle
    assert result.config_hash.startswith("sha256:")


def test_queue_stored_hash_matches_independent_computation(tmp_path):
    """Drift pin: the hash the queue stores must equal llamacpp.config_hash
    computed here directly. Break the gate's hash assembly -> this goes red."""
    env = seed_env(tmp_path, with_trial=False)
    db_path = Path(env["config"].data_dir) / "lbl.db"
    runner = SimpleNamespace(gpu_lock=SimpleNamespace(
        available=lambda: True, holder=None))
    queue = QueueService(env["config"], db_path, runner=runner, events=None)
    result = queue.enqueue_experiment_configs(env["experiment_id"], [{}])
    assert result["queued"], result["rejected"]
    conn = connect(db_path)
    try:
        trial = get_trial(conn, result["queued"][0])
        model = get_model(conn, env["model_id"])
        expected = llamacpp.config_hash(
            model_id=env["model_id"],
            model_sha256=(model or {}).get("sha256"),
            build_id=env["build_id"], config={}, modules=["throughput"],
        )
        assert trial["config_hash"] == expected
    finally:
        conn.close()


def test_bayesian_stored_hash_matches_independent_computation(tmp_path):
    """Drift pin: the hash the bayesian ask path stores must equal
    llamacpp.config_hash computed here directly (the trial config minus
    device/modules is exactly the hashed config; the space carries no device).
    Break the bundle's build_id or the gate's hash assembly -> red."""
    env = seed_env(tmp_path, with_trial=False)
    db_path = Path(env["config"].data_dir) / "lbl.db"
    conn = connect(db_path)
    try:
        experiment_id = create_experiment(conn, {
            "name": "bayes-pin", "description": "", "model_ids": [env["model_id"]],
            "build_id": env["build_id"], "devices": ["ROCm0"],
            "space": {"x": {"type": "int_range", "lo": 0, "hi": 16}},
            "strategy": {"type": "bayesian", "count": 5, "seed": 42},
            "objectives": [{"metric": "score", "direction": "maximize"}],
            "modules": ["throughput"], "constraints": [],
        })
        experiment = get_experiment(conn, experiment_id)
        build = get_build(conn, experiment["build_id"])
        model = get_model(conn, env["model_id"])
    finally:
        conn.close()
    manager = BayesianManager(experiment, app_config=env["config"], db_path=db_path,
                              build=build, model=model)
    asked = manager.ask_next()
    assert asked is not None, manager.last_violations
    conn = connect(db_path)
    try:
        trial = get_trial(conn, asked["trial_id"])
        config = {k: v for k, v in trial["config"].items()
                  if k not in ("device", "modules")}
        expected = llamacpp.config_hash(
            model_id=env["model_id"], model_sha256=(model or {}).get("sha256"),
            build_id=env["build_id"], config=config,
            modules=trial["config"]["modules"],
        )
        assert trial["config_hash"] == expected
    finally:
        conn.close()


def test_rerun_stored_hash_matches_independent_computation(tmp_path):
    """Drift pin: the hash _insert_rerun stores must equal llamacpp.config_hash
    computed here directly (the new trial's config minus device/modules is the
    hashed config). Break the gate's hash assembly -> red."""
    env = seed_env(tmp_path, with_trial=True)
    db_path = Path(env["config"].data_dir) / "lbl.db"
    conn = connect(db_path)
    try:
        experiment = get_experiment(conn, env["experiment_id"])
        trial = get_trial(conn, env["trial_id"])
        new_id = _insert_rerun(conn, experiment, trial, 3)
        new_trial = get_trial(conn, new_id)
        model = get_model(conn, trial["model_id"])
        config = {k: v for k, v in new_trial["config"].items()
                  if k not in ("device", "modules")}
        expected = llamacpp.config_hash(
            model_id=trial["model_id"],
            model_sha256=(model or {}).get("sha256"),
            build_id=experiment["build_id"], config=config,
            modules=new_trial["config"]["modules"],
        )
        assert new_trial["config_hash"] == expected
    finally:
        conn.close()