"""M5 Bayesian-optimization tests (plan-m5 A2-A9). Everything is offline: the
ask-tell study is driven over a fake build/model (no real model bytes, no GPU),
the queue tests use the M2 StubRunner, and the staged-pruning test uses the M3
fake server with scripted timings. Nothing touches llama-swap or the resident
llama-server. Optuna studies live in ``data/optuna.db`` under each test's
``tmp_path``, so runs never bleed into one another."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from optuna.trial import TrialState

from fakes import MEMINFO_FIXTURE, SHARD_META, SHARD_TENSORS, write_gguf
from lbl.db import connect
from lbl.db.repo import (
    create_experiment,
    get_build,
    get_experiment,
    get_model,
    get_trial,
    insert_measurement,
    insert_resource_samples,
    insert_trial,
    list_measurements,
    list_trials,
    update_experiment,
    update_trial,
    upsert_model,
)
from lbl.main import create_app
from lbl.optimizer.bayesian import (
    INFEASIBLE_OFFSET,
    BayesianManager,
    build_sampler,
    suggest_config,
)
from lbl.optimizer.pareto import dominates, pareto_front
from lbl.optimizer.space import values_for
from lbl.runner import queue as queue_module
from lbl.runner.base import utcnow
from lbl.services.models import scan_model_dir
from m2_support import make_runner, run_trial_sync, seed_env
from test_queue import StubRunner, _alerts, _await, make_queue

# Scripted server timings: pp = 512*1000/200,
# tg = 64*1000/1600. first_chunk_delay_s drives the client-measured ttft.
SCRIPTED_TIMINGS = {"prompt_n": 512, "prompt_ms": 200.0, "predicted_n": 64,
                    "predicted_ms": 1600.0, "cache_n": 0}


@pytest.fixture(autouse=True)
def fast_queue(monkeypatch):
    """Queue polling/watchdog at test speed (the M2 fixture is module-local)."""
    monkeypatch.setattr(queue_module, "POLL_INTERVAL_S", 0.05)
    monkeypatch.setattr(queue_module, "WATCHDOG_INTERVAL_S", 0.05)


# ------------------------------------------------------------------ helpers

def _db(env) -> Path:
    return Path(env["config"].data_dir) / "lbl.db"


def _conn(env):
    return connect(_db(env))


def hermetic_meminfo(env):
    """Fake meminfo so budget arithmetic never reads the real /proc."""
    proc = Path(env["config"].proc_root)
    proc.mkdir(parents=True, exist_ok=True)
    (proc / "meminfo").write_text(MEMINFO_FIXTURE)


def make_client(env):
    return TestClient(create_app(env["config"]))


def bayesian_space(hi_x: int = 16, hi_y: int = 12) -> dict:
    return {"x": {"type": "int_range", "lo": 0, "hi": hi_x},
            "y": {"type": "int_range", "lo": 0, "hi": hi_y}}


def create_bayesian_exp(env, *, count: int = 30, seed: int = 42, objectives=None,
                        space=None, modules=None, constraints=None,
                        n_prompt=None, n_gen=None) -> int:
    conn = _conn(env)
    try:
        return create_experiment(conn, {
            "name": "bayes", "description": "", "model_ids": [env["model_id"]],
            "build_id": env["build_id"], "devices": ["ROCm0"],
            "space": space if space is not None else bayesian_space(),
            "strategy": {"type": "bayesian", "count": count, "seed": seed},
            "objectives": objectives or [{"metric": "score", "direction": "maximize"}],
            "modules": modules or ["throughput"],
            "constraints": constraints or [],
            "n_prompt": n_prompt, "n_gen": n_gen,
        })
    finally:
        conn.close()


def make_manager(env, experiment_id: int) -> BayesianManager:
    conn = _conn(env)
    try:
        experiment = get_experiment(conn, experiment_id)
        build = get_build(conn, experiment["build_id"])
    finally:
        conn.close()
    return BayesianManager(experiment, app_config=env["config"], db_path=_db(env),
                           build=build, model=None)


def add_measurement(env, trial_id: int, metric: str, value: float,
                    *, module: str = "throughput") -> None:
    conn = _conn(env)
    try:
        insert_measurement(conn, {
            "trial_id": trial_id, "module": module, "metric": metric,
            "context_depth": None, "concurrency": None, "unit": "",
            "samples": [value], "samples_source": "raw", "n": 1,
            "mean": value, "median": value, "stddev": 0.0, "min": value,
            "max": value, "tags": [],
        })
    finally:
        conn.close()


def complete_trial(env, trial_id: int) -> None:
    conn = _conn(env)
    try:
        update_trial(conn, trial_id, {"status": "completed", "finished_at": utcnow()})
    finally:
        conn.close()


def exp_status(env, experiment_id: int) -> str:
    conn = _conn(env)
    try:
        exp = get_experiment(conn, experiment_id)
        return exp["status"] if exp else "missing"
    finally:
        conn.close()


def trial_rows(env, experiment_id: int) -> list[dict]:
    conn = _conn(env)
    try:
        return list_trials(conn, experiment_id=experiment_id)
    finally:
        conn.close()


# ---------------------------------------------------------------- A2 converge

def test_a2_convergence_tpe_reaches_grid_optimum(tmp_path):
    # A2: TPE finds the grid optimum within the trial budget. Space
    # x in [0,16] x y in [0,12] = 221 grid points; score peaks at (8, 4) with
    # 100. TPE (seed 42, budget 30) must reach >= 95% of the grid best using
    # fewer trials than a full grid sweep.
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    exp_id = create_bayesian_exp(env, count=30, seed=42)
    manager = make_manager(env, exp_id)
    grid_best = 100.0
    grid_size = 17 * 13  # x: 0..16 (17 values) * y: 0..12 (13 values) = 221
    best = None
    gate = None
    while manager.told_count < manager.budget:
        result = manager.ask_next()
        if result is None:
            break
        gate = result["gate"]
        cfg = result["config"]
        score = 100.0 - (cfg["x"] - 8) ** 2 - (cfg["y"] - 4) ** 2
        add_measurement(env, result["trial_id"], "score", score)
        complete_trial(env, result["trial_id"])
        manager.tell(result["trial_id"])
        if best is None or score > best:
            best = score
    assert manager.told_count == manager.budget == 30
    assert best is not None and best >= 0.95 * grid_best
    assert manager.budget < grid_size  # 30 told trials < 221 grid points
    assert gate == "validity-registry"


# ------------------------------------------------- A3 tell / dedupe / max-fail

def test_a3_tell_fail_for_failed_trial(tmp_path):
    # A3: a failed trial is told FAIL (never a value, never COMPLETE).
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    exp_id = create_bayesian_exp(env, count=3, seed=42)
    manager = make_manager(env, exp_id)
    result = manager.ask_next()
    assert result is not None
    conn = _conn(env)
    try:
        update_trial(conn, result["trial_id"], {"status": "failed",
                                                "failure_reason": "crash"})
    finally:
        conn.close()
    manager.tell(result["trial_id"])
    states = [t.state for t in manager.study.trials]
    assert TrialState.FAIL in states
    assert TrialState.COMPLETE not in states
    assert manager.told_count == 1


def test_a3_tell_fail_when_objective_metric_missing(tmp_path):
    # A3: a completed trial missing its objective metric is told FAIL, never 0.
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    exp_id = create_bayesian_exp(env, count=3, seed=42)
    manager = make_manager(env, exp_id)
    result = manager.ask_next()
    assert result is not None
    complete_trial(env, result["trial_id"])  # completed, but NO score row
    manager.tell(result["trial_id"])
    states = [t.state for t in manager.study.trials]
    assert TrialState.FAIL in states


# ------------------------------------------------- infeasible penalty (QW-3)

def _told_values(manager) -> list[float]:
    """The study's COMPLETE trial values in ask order — the penalised values the
    surrogate actually receives (QW-3 assertions read these)."""
    completed = [t for t in manager.study.trials if t.state == TrialState.COMPLETE]
    return [t.values[0] for t in sorted(completed, key=lambda t: t.number)]


def test_t2_infeasible_penalty_maximize_and_minimize(tmp_path):
    # QW-3: a constraint-violating trial is told a penalised value so the
    # surrogate ranks it below every feasible trial. maximize: value - 1e9;
    # minimize: value + 1e9 (additive, worse = larger).
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    constraint = [{"metric": "ttft_ms", "comparator": "<=", "threshold": 10}]

    def ask_tell(manager, *, score, ttft):
        result = manager.ask_next()
        assert result is not None
        add_measurement(env, result["trial_id"], "score", score)
        add_measurement(env, result["trial_id"], "ttft_ms", ttft)
        complete_trial(env, result["trial_id"])
        manager.tell(result["trial_id"])

    # maximize direction: infeasible (ttft 200 > 10) told BELOW the feasible trial
    exp_max = create_bayesian_exp(env, count=4, seed=42,
                                  objectives=[{"metric": "score", "direction": "maximize"}],
                                  constraints=constraint)
    manager = make_manager(env, exp_max)
    ask_tell(manager, score=50.0, ttft=200.0)  # infeasible
    ask_tell(manager, score=50.0, ttft=5.0)    # feasible
    bad, good = _told_values(manager)
    assert bad == pytest.approx(50.0 - INFEASIBLE_OFFSET)
    assert bad < good

    # minimize direction: infeasible penalised UPWARD (worse = larger)
    exp_min = create_bayesian_exp(env, count=4, seed=42,
                                  objectives=[{"metric": "score", "direction": "minimize"}],
                                  constraints=constraint)
    manager = make_manager(env, exp_min)
    ask_tell(manager, score=50.0, ttft=200.0)  # infeasible
    ask_tell(manager, score=50.0, ttft=5.0)    # feasible
    bad_min, good_min = _told_values(manager)
    assert bad_min == pytest.approx(50.0 + INFEASIBLE_OFFSET)
    assert good_min < bad_min  # feasible ranks better (smaller) in minimize


def test_t2_telemetry_metric_precedence(tmp_path):
    # QW-3: a telemetry-derived metric wins over a measurement row of the same
    # name (telemetry precedence over measurement).
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    exp_id = create_bayesian_exp(env, count=3, seed=42,
                                 objectives=[{"metric": "vram_peak_mb",
                                              "direction": "maximize"}])
    manager = make_manager(env, exp_id)
    result = manager.ask_next()
    assert result is not None
    tid = result["trial_id"]
    conn = _conn(env)
    try:
        insert_resource_samples(conn, [{"trial_id": tid, "t_offset_ms": 0,
                                        "phase": "bench", "vram_used_mb": 100.0}])
    finally:
        conn.close()
    add_measurement(env, tid, "vram_peak_mb", 999.0)  # conflicting measurement row
    complete_trial(env, tid)
    manager.tell(tid)
    (value,) = _told_values(manager)
    assert value == pytest.approx(100.0)  # telemetry wins, not the 999 measurement


def test_a3_dedupe_cached_tell_never_reruns(tmp_path):
    # A3: a config_hash already completed is told from cache — no second trial
    # row, no re-run. A single-config space forces every re-ask to be a duplicate.
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    space = {"x": {"type": "choice", "values": [0]},
             "y": {"type": "choice", "values": [0]}}
    exp_id = create_bayesian_exp(env, count=3, seed=42, space=space)
    manager = make_manager(env, exp_id)
    r1 = manager.ask_next()
    assert r1 is not None
    add_measurement(env, r1["trial_id"], "score", 100.0)
    complete_trial(env, r1["trial_id"])
    manager.tell(r1["trial_id"])
    assert manager.told_count == 1
    r2 = manager.ask_next()  # the only config is a duplicate -> cached tells
    assert r2 is None
    assert manager.told_count == 3  # budget met via cached tells, nothing re-run
    assert len(trial_rows(env, exp_id)) == 1  # dedupe never inserts a row
    complete = sum(1 for t in manager.study.trials if t.state == TrialState.COMPLETE)
    assert complete == 3  # cached tells reuse the completed trial's values


def test_a3_max_failures_pauses_experiment(tmp_path):
    # A3: failed trials reaching max_failures_fraction of the budget pause the
    # experiment (sticky) with a system.alert kind max_failures; no further asks.
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    exp_id = create_bayesian_exp(env, count=5, seed=42)  # 5 * 0.2 = 1 failure
    queue, stub, bus = make_queue(env, StubRunner(failure=("failed", "crash")))
    conn = _conn(env)
    try:
        queue.enqueue_bayesian(exp_id)
    finally:
        conn.close()

    async def main():
        queue.start()
        try:
            assert await _await(lambda: exp_status(env, exp_id) == "paused")
            assert await _await(lambda: len(stub.calls) >= 1)
            alerts = _alerts(bus)
            assert any(a.get("kind") == "max_failures" for a in alerts)
            await asyncio.sleep(0.2)  # the pause must stop further asks
            assert len(trial_rows(env, exp_id)) == 1
        finally:
            await queue.stop()

    asyncio.run(main())


def test_a3_mf_pause_resume_continues_search(tmp_path):
    # A3/M5: resuming a max-failures-paused bayesian experiment sets it back to
    # running so the ask-tell search continues (fresh asks learn from failures).
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    exp_id = create_bayesian_exp(env, count=5, seed=42)
    queue, stub, bus = make_queue(env, StubRunner(failure=("failed", "crash")))
    conn = _conn(env)
    try:
        queue.enqueue_bayesian(exp_id)
    finally:
        conn.close()

    async def main():
        queue.start()
        try:
            assert await _await(lambda: exp_status(env, exp_id) == "paused")
            calls_before = len(stub.calls)
            assert calls_before >= 1
            queue.resume_experiment(exp_id)
            assert exp_status(env, exp_id) == "running"  # the search resumes
            assert await _await(lambda: len(stub.calls) >= calls_before + 1)
        finally:
            await queue.stop()

    asyncio.run(main())


def test_asked_configs_carry_experiment_token_defaults(tmp_path):
    # Experiment-level n_prompt/n_gen (007) land in every asked config before
    # the gate, the config hash and the trial row.
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    exp_id = create_bayesian_exp(env, count=3, seed=42, n_prompt=4096, n_gen=512)
    manager = make_manager(env, exp_id)
    result = manager.ask_next()
    assert result is not None
    conn = _conn(env)
    try:
        trial = get_trial(conn, result["trial_id"])
    finally:
        conn.close()
    assert trial["config"]["n_prompt"] == 4096
    assert trial["config"]["n_gen"] == 512


# ------------------------------------------------- A3 ask-error resilience

BAD_SPACE = {"n_batch": {"type": "fixed", "value": "1024 4096 2"},
             "n_ubatch": {"type": "fixed", "value": 2048}}


def test_ask_error_pauses_experiment_and_keeps_the_queue_alive(tmp_path):
    # A malformed space (a fixed string the gate int()s - exp 26's crash) must
    # not kill the worker task: the experiment pauses with the error recorded
    # (experiments.error, settings intact for editing), a system.alert kind
    # ask_error fires, the pause is sticky, and the next healthy experiment
    # still gets its asks.
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    bad_id = create_bayesian_exp(env, count=5, seed=42, space=BAD_SPACE)
    good_id = create_bayesian_exp(env, count=3, seed=7)
    queue, stub, bus = make_queue(env, StubRunner())
    conn = _conn(env)
    try:
        queue.enqueue_bayesian(bad_id)
        queue.enqueue_bayesian(good_id)
    finally:
        conn.close()

    async def main():
        queue.start()
        try:
            assert await _await(lambda: exp_status(env, bad_id) == "paused")
            conn = _conn(env)
            try:
                bad = get_experiment(conn, bad_id)
            finally:
                conn.close()
            assert bad["error"] and "1024 4096 2" in bad["error"]
            assert bad["space"] == BAD_SPACE  # settings intact, not cleared
            assert any(a.get("kind") == "ask_error" for a in _alerts(bus))
            # The worker survived the bad experiment: the good one still runs.
            assert await _await(lambda: len(stub.calls) >= 1)
            await asyncio.sleep(0.2)  # sticky pause: no ask loop, no churn
            assert exp_status(env, bad_id) == "paused"
        finally:
            await queue.stop()

    asyncio.run(main())


def test_ask_error_resume_clears_error_and_continues(tmp_path):
    # Resume lifts an ask-error pause from the DB state alone (the error column
    # is the sticky marker, so this also works after a restart): running +
    # error cleared, and with the config fixed the search proceeds.
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    exp_id = create_bayesian_exp(env, count=5, seed=42, space=BAD_SPACE)
    conn = _conn(env)
    try:
        update_experiment(conn, exp_id, {"status": "paused", "error": "boom"})
    finally:
        conn.close()
    queue, stub, bus = make_queue(env, StubRunner())
    queue.resume_experiment(exp_id)
    assert exp_status(env, exp_id) == "running"
    conn = _conn(env)
    try:
        exp = get_experiment(conn, exp_id)
    finally:
        conn.close()
    assert exp["error"] is None
    conn = _conn(env)
    try:
        update_experiment(conn, exp_id, {"space": bayesian_space()})
    finally:
        conn.close()

    async def main():
        queue.start()
        try:
            assert await _await(lambda: len(stub.calls) >= 1)
        finally:
            await queue.stop()

    asyncio.run(main())


def test_experiment_page_shows_the_ask_error(tmp_path):
    """The recorded ask error renders on the experiment page (persisted, so it
    survives refresh) with the edit-then-resume guidance."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    experiment_id = client.post("/api/experiments", json={
        "name": "err-page", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": {"n_cpu_moe": {"type": "choice", "values": [0, 8]}},
    }).json()["experiment"]["id"]
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        update_experiment(conn, experiment_id,
                          {"error": "ValueError: bad n_batch", "status": "paused"})
    finally:
        conn.close()
    page = client.get(f"/ui/experiments/{experiment_id}")
    assert page.status_code == 200
    assert "Ask error" in page.text
    assert "ValueError: bad n_batch" in page.text
    assert "then Resume" in page.text


def test_ask_survives_per_layer_head_count_kv_model(tmp_path):
    """Regression (exp 33): a model whose GGUF stores attention.head_count_kv
    as a per-layer array (gemma4-style hybrid; llama.cpp types the key
    int | Sequence[int]) crashed the bayesian ask gate inside the placement
    estimator ("can't multiply sequence by non-int of type 'float'"). The ask
    must gate normally and insert its trial."""
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    model_dir = tmp_path / "array-kv"
    model_dir.mkdir()
    meta = {**SHARD_META, "testarch.attention.head_count_kv": [2, 1]}
    write_gguf(model_dir / "m-00001-of-00001.gguf", meta, SHARD_TENSORS)
    scanned = scan_model_dir(model_dir)
    assert scanned is not None
    conn = _conn(env)
    try:
        model_id = upsert_model(conn, scanned)
        experiment_id = create_experiment(conn, {
            "name": "array-kv", "description": "", "model_ids": [model_id],
            "build_id": env["build_id"], "devices": ["ROCm0"],
            "space": bayesian_space(),
            "strategy": {"type": "bayesian", "count": 3, "seed": 42},
            "objectives": [{"metric": "score", "direction": "maximize"}],
            "modules": ["throughput"], "constraints": [],
        })
        experiment = get_experiment(conn, experiment_id)
        build = get_build(conn, env["build_id"])
        model = get_model(conn, model_id)
    finally:
        conn.close()
    manager = BayesianManager(experiment, app_config=env["config"],
                              db_path=_db(env), build=build, model=model)
    result = manager.ask_next()
    assert result is not None  # gated normally: no crash, no FAIL re-samples
    assert result["gate"] == "validity-registry"


def test_all_rejected_asks_record_an_error_not_silent_completion(tmp_path):
    """A space every config of which violates the gate (n_ubatch > n_batch,
    fixed) must not burn its budget silently to a zero-trial "completed": the
    experiment pauses with the rejection reason recorded, like any ask failure,
    and an ask_error alert fires."""
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    dead_space = {"n_batch": {"type": "fixed", "value": 1024},
                  "n_ubatch": {"type": "fixed", "value": 4096}}
    exp_id = create_bayesian_exp(env, count=3, seed=42, space=dead_space)
    queue, stub, bus = make_queue(env, StubRunner())
    conn = _conn(env)
    try:
        queue.enqueue_bayesian(exp_id)
    finally:
        conn.close()

    async def main():
        queue.start()
        try:
            assert await _await(lambda: exp_status(env, exp_id) == "paused")
            conn = _conn(env)
            try:
                exp = get_experiment(conn, exp_id)
            finally:
                conn.close()
            assert exp["error"] and "validity gate" in exp["error"]
            assert "n_ubatch_le_n_batch" in exp["error"]  # the reason, not just "failed"
            assert exp["space"] == dead_space  # settings intact for editing
            assert any(a.get("kind") == "ask_error" for a in _alerts(bus))
        finally:
            await queue.stop()

    asyncio.run(main())


# ------------------------------------------------------------------ A4 pareto

def test_a4_pareto_front_hand_checked_set():
    # A4: directions [maximize, minimize]. (1,[5,4]) and (2,[3,2]) are a genuine
    # trade-off (neither dominates the other); (3,[1,9]) is dominated by both.
    directions = ["maximize", "minimize"]
    points = [(1, [5.0, 4.0]), (2, [3.0, 2.0]), (3, [1.0, 9.0])]
    assert pareto_front(points, directions) == [1, 2]


def test_a4_dominance_is_direction_aware():
    assert dominates([5.0, 2.0], [3.0, 4.0], ["maximize", "minimize"]) is True
    assert dominates([3.0, 4.0], [5.0, 2.0], ["maximize", "minimize"]) is False


def test_a4_equal_points_both_survive():
    assert pareto_front([(1, [5.0, 5.0]), (2, [5.0, 5.0])],
                        ["maximize", "minimize"]) == [1, 2]


def test_a4_none_never_proves_dominance():
    assert dominates([10.0, 1.0], [None, 5.0], ["maximize", "minimize"]) is False
    assert dominates([10.0, 1.0], [5.0, None], ["maximize", "minimize"]) is False
    assert dominates([10.0, 1.0], [5.0, 5.0], ["maximize", "minimize"]) is True


def test_a4_build_sampler_types():
    from optuna.samplers import NSGAIISampler, TPESampler
    one = [{"metric": "a", "direction": "maximize"}]
    two = [{"metric": "a", "direction": "maximize"},
           {"metric": "b", "direction": "minimize"}]
    assert isinstance(build_sampler(one, 42, 10), TPESampler)
    assert isinstance(build_sampler(two, 42, 10), NSGAIISampler)


def test_a4_multi_objective_recomputes_pareto(tmp_path):
    # A4: a multi-objective study stores the Pareto front of its completed trials.
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    space = bayesian_space(hi_x=2, hi_y=2)
    objectives = [{"metric": "a", "direction": "maximize"},
                  {"metric": "b", "direction": "minimize"}]
    exp_id = create_bayesian_exp(env, count=4, seed=42, space=space,
                                 objectives=objectives)
    manager = make_manager(env, exp_id)
    points = []
    while manager.told_count < manager.budget:
        result = manager.ask_next()
        if result is None:
            break
        cfg = result["config"]
        a, b = float(cfg["x"]), float(cfg["y"])
        add_measurement(env, result["trial_id"], "a", a)
        add_measurement(env, result["trial_id"], "b", b)
        complete_trial(env, result["trial_id"])
        manager.tell(result["trial_id"])
        points.append((result["trial_id"], [a, b]))
    conn = _conn(env)
    try:
        experiment = get_experiment(conn, exp_id)
    finally:
        conn.close()
    expected = pareto_front(points, ["maximize", "minimize"])
    assert experiment["pareto"] == expected
    assert experiment["pareto"]  # a non-empty front is stored


def test_bayesian_queue_runs_full_trial_budget(tmp_path):
    # Regression: _sync_experiment completed a bayesian experiment as soon as
    # the first trial left no active row, before the study budget was told.
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)

    class MeasuringStub(StubRunner):
        async def run_trial(self, trial, on_event):
            result = await super().run_trial(trial, on_event)
            if result.status == "completed":
                add_measurement(env, int(trial["id"]), "score",
                                float(trial["id"]))
            return result

    exp_id = create_bayesian_exp(env, count=3, seed=42,
                                 space=bayesian_space(hi_x=3, hi_y=3))
    queue, stub, bus = make_queue(env, MeasuringStub())
    conn = _conn(env)
    try:
        queue.enqueue_bayesian(exp_id)
    finally:
        conn.close()

    async def main():
        queue.start()
        try:
            assert await _await(lambda: exp_status(env, exp_id) == "completed")
            manager = make_manager(env, exp_id)
            assert manager.told_count == manager.budget == 3
            assert len(stub.calls) == 3  # every budget slot was a real trial
            assert not [a for a in _alerts(bus)
                        if a.get("kind") == "max_failures"]
        finally:
            await queue.stop()

    asyncio.run(main())


def test_fresh_manager_advances_sampler_sequence(tmp_path):
    # Each queue pass builds a fresh manager from the RDB; Optuna keeps no
    # sampler RNG state, so the sampler must resume the sequence rather than
    # replay its opening draw as duplicate cached tells.
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    exp_id = create_bayesian_exp(env, count=4, seed=42,
                                 space=bayesian_space(hi_x=5, hi_y=5))
    configs = []
    for _ in range(4):
        manager = make_manager(env, exp_id)
        result = manager.ask_next()
        assert result is not None
        configs.append((result["config"]["x"], result["config"]["y"]))
        add_measurement(env, result["trial_id"], "score", 1.0)
        complete_trial(env, result["trial_id"])
        manager.tell(result["trial_id"])
    assert len(set(configs)) == 4


# -------------------------------------------------- A5 validator + pruning

def test_a5_validator_rejects_bad_module_order(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    resp = client.post("/api/experiments", json={
        "name": "bad-order", "description": "", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "modules": ["concurrency", "throughput"],  # concurrency must be last
        "objectives": [{"metric": "tg_tps", "direction": "maximize"}],
    })
    assert resp.status_code == 400
    assert "concurrency" in resp.json()["detail"]


def test_a5_validator_rejects_unmeasurable_constraint(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    resp = client.post("/api/experiments", json={
        "name": "bad-constraint", "description": "", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "modules": ["throughput"],  # throughput measures pp_tps/tg_tps only
        "objectives": [{"metric": "tg_tps", "direction": "maximize"}],
        "constraints": [{"metric": "ttft_ms", "comparator": "<=", "threshold": 100}],
    })
    assert resp.status_code == 400
    assert "ttft_ms" in resp.json()["detail"]


def test_a5_validator_patch_checks_merged_view(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    resp = client.post("/api/experiments", json={
        "name": "ok", "description": "", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "modules": ["throughput"],
        "objectives": [{"metric": "tg_tps", "direction": "maximize"}],
    })
    assert resp.status_code == 200
    exp_id = resp.json()["experiment"]["id"]
    # A partial patch must still leave the experiment staggable: agg_tps needs
    # the concurrency module, which the merged view does not select.
    resp = client.patch(f"/api/experiments/{exp_id}", json={
        "constraints": [{"metric": "agg_tps", "comparator": ">=", "threshold": 1}]})
    assert resp.status_code == 400


def test_a5_staged_pruning_stops_on_constraint_violation(tmp_path):
    # A5: a staged constraint violated mid-run stores the trial ``pruned`` (no
    # failure_reason) and keeps the measurements gathered so far. server_latency
    # with a 0.2s first-chunk delay gives ttft ~200ms, far over the 10ms cap.
    env = seed_env(tmp_path, modules=["server_latency"],
                   server_script={"timings": SCRIPTED_TIMINGS,
                                 "first_chunk_delay_s": 0.2,
                                 "prefix_cache": {"enabled": False}},
                   trial_config={"repetitions": 1, "prefix_cache": False,
                                 "server_depths": [512]})
    hermetic_meminfo(env)
    conn = _conn(env)
    try:
        update_experiment(conn, env["experiment_id"], {
            "constraints": [{"metric": "ttft_ms", "comparator": "<=",
                             "threshold": 10}]})
    finally:
        conn.close()
    runner = make_runner(env["config"])
    result, _ = run_trial_sync(runner, env["trial_id"])
    assert result.status == "pruned"
    assert result.failure_reason is None
    conn = _conn(env)
    try:
        rows = list_measurements(conn, env["trial_id"])
    finally:
        conn.close()
    assert any(r["metric"] == "ttft_ms" for r in rows)  # measurements kept


# ------------------------------------------------------------- A6 resume

def test_a6_study_resumes_across_restart(tmp_path):
    # A6: told_count persists in data/optuna.db, so a fresh manager (a restart)
    # resumes the same study and continues the search.
    env = seed_env(tmp_path, with_trial=False, modules=["throughput"])
    hermetic_meminfo(env)
    exp_id = create_bayesian_exp(env, count=5, seed=42)
    manager1 = make_manager(env, exp_id)
    for _ in range(2):
        result = manager1.ask_next()
        assert result is not None
        add_measurement(env, result["trial_id"], "score", 50.0)
        complete_trial(env, result["trial_id"])
        manager1.tell(result["trial_id"])
    assert manager1.told_count == 2
    manager2 = make_manager(env, exp_id)  # a fresh manager over the same study
    assert manager2.told_count == 2  # persisted, not reset
    assert manager2.budget == 5
    result = manager2.ask_next()  # the search continues
    assert result is not None
    add_measurement(env, result["trial_id"], "score", 60.0)
    complete_trial(env, result["trial_id"])
    manager2.tell(result["trial_id"])
    # grew past the persisted count. The resumed sampler may propose a
    # config already completed; such proposals are deduped from cache (no
    # re-run) before the new trial is told.
    assert manager2.told_count >= 3


# ------------------------------------------------- A7 results / compare / export

def _seed_trials(env, n: int) -> tuple[int, list[int]]:
    conn = _conn(env)
    try:
        exp_id = create_experiment(conn, {
            "name": "res", "description": "", "model_ids": [env["model_id"]],
            "build_id": env["build_id"], "devices": ["ROCm0"],
            "modules": ["throughput"]})
        ids = [insert_trial(conn, {
            "experiment_id": exp_id, "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["throughput"]},
        }) for _ in range(n)]
    finally:
        conn.close()
    return exp_id, ids


def test_a7_results_cursor_pagination(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    _exp_id, ids = _seed_trials(env, 5)
    add_measurement(env, ids[0], "tg_tps", 10.0)
    add_measurement(env, ids[2], "tg_tps", 20.0)

    resp = client.get("/api/results", params={"limit": 2})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert body["next_cursor"] == str(body["items"][-1]["id"])
    resp2 = client.get("/api/results", params={"limit": 2, "cursor": body["next_cursor"]})
    assert resp2.json()["count"] == 2
    # the metric filter keeps only trials that measured it
    resp3 = client.get("/api/results", params={"metric": "tg_tps"})
    assert {item["id"] for item in resp3.json()["items"]} == {ids[0], ids[2]}


def test_a7_compare_matrix_has_explicit_nulls(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    exp_id, ids = _seed_trials(env, 2)
    add_measurement(env, ids[0], "tg_tps", 10.0)
    add_measurement(env, ids[1], "pp_tps", 20.0)
    resp = client.get("/api/compare", params={"trial_ids": f"{ids[0]},{ids[1]}"})
    assert resp.status_code == 200
    metrics = resp.json()["metrics"]
    assert metrics["tg_tps"][str(ids[0])] == 10.0
    assert metrics["tg_tps"][str(ids[1])] is None  # explicit null, never omitted
    assert metrics["pp_tps"][str(ids[0])] is None
    assert metrics["pp_tps"][str(ids[1])] == 20.0


def test_a7_export_cmd_alias_matches_shell(tmp_path):
    env = seed_env(tmp_path, modules=["throughput"])  # seeds one trial
    client = make_client(env)
    tid = env["trial_id"]
    shell = client.get(f"/api/trials/{tid}/export", params={"format": "shell"})
    cmd = client.get(f"/api/export/{tid}", params={"format": "cmd"})
    assert shell.status_code == 200
    assert cmd.status_code == 200
    assert shell.text == cmd.text  # cmd is an alias of shell
    assert client.get(f"/api/export/{tid}", params={"format": "csv"}).status_code == 400


# --------------------------------------------------------------- A8 charts

def _seed_objective_exp(env, objectives, trials) -> int:
    """trials: list of (config, status, optuna_number, [(metric, value), ...])."""
    conn = _conn(env)
    try:
        exp_id = create_experiment(conn, {
            "name": "chart", "description": "", "model_ids": [env["model_id"]],
            "build_id": env["build_id"], "devices": ["ROCm0"],
            "modules": ["throughput"], "objectives": objectives})
        rows = []
        for config, status, number, measurements in trials:
            tid = insert_trial(conn, {
                "experiment_id": exp_id, "model_id": env["model_id"],
                "config": config, "status": status, "optuna_trial_number": number})
            rows.append((tid, measurements))
    finally:
        conn.close()
    for tid, measurements in rows:
        for metric, value in measurements:
            add_measurement(env, tid, metric, value)
    return exp_id


def test_a8_optimization_history_shape(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    exp_id = _seed_objective_exp(
        env, [{"metric": "score", "direction": "maximize"}],
        [({"x": 1}, "completed", 0, [("score", 10.0)]),
         ({"x": 2}, "completed", 1, [("score", 20.0)])])
    resp = client.get("/api/charts/optimization-history",
                      params={"experiment_id": exp_id})
    assert resp.status_code == 200
    body = resp.json()
    names = [s["name"] for s in body["series"]]
    assert "score" in names and "best score" in names
    best = next(s for s in body["series"] if s["name"] == "best score")
    assert best["points"][-1]["y"] == 20.0  # best-so-far carries the max forward
    assert body["x"]["label"] == "optuna trial"


def test_a8_param_importance_shape(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    exp_id = _seed_objective_exp(
        env, [{"metric": "score", "direction": "maximize"}],
        [({"x": 1}, "completed", 0, [("score", 10.0)]),
         ({"x": 2}, "completed", 1, [("score", 20.0)])])
    resp = client.get("/api/charts/param-importance",
                      params={"experiment_id": exp_id})
    assert resp.status_code == 200
    series = resp.json()["series"][0]
    assert series["name"] == "score"
    x_point = next(p for p in series["points"] if p["x"] == "x")
    assert 0.0 <= x_point["y"] <= 1.0  # eta-squared is bounded
    assert x_point["meta"]["n_groups"] == 2


def test_a8_pareto_chart_shape(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    objectives = [{"metric": "a", "direction": "maximize"},
                  {"metric": "b", "direction": "minimize"}]
    exp_id = _seed_objective_exp(
        env, objectives,
        [({"x": 1}, "completed", 0, [("a", 5.0), ("b", 4.0)]),
         ({"x": 2}, "completed", 1, [("a", 3.0), ("b", 2.0)])])
    conn = _conn(env)
    try:
        rows = list_trials(conn, experiment_id=exp_id)
        update_experiment(conn, exp_id, {"pareto": [int(t["id"]) for t in rows]})
    finally:
        conn.close()
    resp = client.get("/api/charts/pareto", params={"experiment_id": exp_id})
    assert resp.status_code == 200
    series = resp.json()["series"][0]
    assert series["style_hint"] == "scatter"
    flags = {p["meta"]["trial_id"]: p["meta"]["pareto"] for p in series["points"]}
    assert all(flags.values())  # every plotted trial is on the stored front


def test_a8_pareto_chart_needs_two_objectives(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    exp_id = _seed_objective_exp(
        env, [{"metric": "score", "direction": "maximize"}],
        [({"x": 1}, "completed", 0, [("score", 10.0)])])
    resp = client.get("/api/charts/pareto", params={"experiment_id": exp_id})
    assert resp.status_code == 400


def test_a4_experiment_page_highlights_pareto(tmp_path):
    # A4: the experiment page badges trials on the stored Pareto front.
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    objectives = [{"metric": "a", "direction": "maximize"},
                  {"metric": "b", "direction": "minimize"}]
    exp_id = _seed_objective_exp(
        env, objectives,
        [({"x": 1}, "completed", 0, [("a", 5.0), ("b", 4.0)]),
         ({"x": 2}, "completed", 1, [("a", 3.0), ("b", 2.0)])])
    conn = _conn(env)
    try:
        rows = list_trials(conn, experiment_id=exp_id)
        update_experiment(conn, exp_id, {"pareto": [int(t["id"]) for t in rows]})
    finally:
        conn.close()
    resp = client.get(f"/ui/experiments/{exp_id}")
    assert resp.status_code == 200
    assert "[pareto]" in resp.text


def test_a7_compare_page_renders(tmp_path):
    # A7: the Compare UI page renders the side-by-side metric matrix.
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    _exp_id, ids = _seed_trials(env, 2)
    add_measurement(env, ids[0], "tg_tps", 10.0)
    add_measurement(env, ids[1], "pp_tps", 20.0)
    resp = client.get("/ui/compare", params={"trial_ids": f"{ids[0]},{ids[1]}"})
    assert resp.status_code == 200
    assert "tg_tps" in resp.text
    assert "pp_tps" in resp.text


# ------------------------------------------------------- A9 remeasure-top-k

def test_a9_remeasure_top_k(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    exp_id = _seed_objective_exp(
        env, [{"metric": "score", "direction": "maximize"}],
        [({"x": 1}, "completed", None, [("score", 10.0)]),
         ({"x": 2}, "completed", None, [("score", 30.0)])])
    resp = client.post(f"/api/experiments/{exp_id}/remeasure-top-k",
                       json={"k": 2, "repetitions": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["new_trial_ids"]) == 2
    # maximize: the higher score ranks first
    assert body["ranked"][0]["value"] == 30.0
    assert body["ranked"][1]["value"] == 10.0
    conn = _conn(env)
    try:
        for new_id, entry in zip(body["new_trial_ids"], body["ranked"]):
            new = get_trial(conn, new_id)
            assert new["rerun_of_trial_id"] == entry["trial_id"]
            assert new["config"]["repetitions"] == 3  # repetitions override
            assert new["config_hash"]  # recomputed for the changed config
    finally:
        conn.close()


def test_bayesian_log_int_range_matches_grid_expansion():
    # ST-2 drift pin: the suggestion path must use the SAME validated
    # generator as grid expansion (space.values_for), so a spec is sampled
    # from the identical grid or rejected identically.
    spec = {"type": "log_int_range", "lo": 1, "hi": 16, "factor": 2}
    trial = SimpleNamespace(suggest_categorical=lambda key, choices: choices)
    assert suggest_config(trial, {"x": spec})["x"] == values_for(spec)
    # A factor-less spec is rejected by the grid path; bayesian must reject
    # it the same way instead of silently defaulting to factor=2.
    with pytest.raises(ValueError, match="factor"):
        suggest_config(trial, {"x": {"type": "log_int_range", "lo": 1, "hi": 16}})