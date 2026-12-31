"""LocalRunner bench-stage tests (plan-m2 A2/A3): throughput trials over fake
llama-bench binaries, batching with per-config row attribution, failure
taxonomy, cancellation and the capped trial log. All offline: fake binaries,
injected proc/sysfs/telemetry sources, no GPU compute, no real model bytes."""

import asyncio
import json
import time
from pathlib import Path

import pytest

from fakes import SHARD_META, SHARD_TENSORS, write_gguf
from lbl.core import hostos
from lbl.db import connect
from lbl.db.repo import get_trial, insert_trial, list_measurements, list_resource_samples
from lbl.runner.base import _Context
from lbl.runner.failure import classify_failure
from lbl.runner.local import attribute_rows, batch_config_for
from lbl.runner.triallog import _CappedWriter
from m2_support import attach_scanned_model, make_runner, run_trial_sync, seed_env, trial_log_path


def trial_row(config, trial_id: int) -> _Context:
    return _Context(trial_id=trial_id, row={}, experiment={}, build=None, model=None,
                    config=config, modules=["throughput"], device="ROCm0",
                    model_path=None)


# ------------------------------------------------------------------ taxonomy

def test_classify_failure_taxonomy():
    assert classify_failure(0, "") is None
    assert classify_failure(1, "ggml_cuda_hmalloc: failed to allocate: out of memory") == "oom_load"
    assert classify_failure(1, "out of memory", healthy=True) == "oom_runtime"
    assert classify_failure(2, "error: unknown argument --x") == "bad_flag"
    assert classify_failure(139, "internal error") == "crash"
    # bare "oom" must not match "room"/"zoom" (SPEC 5.4 taxonomy needles)
    assert classify_failure(1, "no room left in the conference") == "crash"


def test_batch_config_for_rules():
    a = {"device": "ROCm0", "n_gpu_layers": 16}
    b = {"device": "ROCm0", "n_gpu_layers": 32}
    batch = batch_config_for([a, b])
    assert batch == {"device": "ROCm0", "n_gpu_layers": [16, 32]}
    # a key only one member sets would change semantics for the other: refuse
    assert batch_config_for([a, {"device": "ROCm0"}]) is None
    # differing extra_args refuse
    assert batch_config_for([{"extra_args": ["--x"]}, {"extra_args": ["--y"]}]) is None
    # list-valued axis with differing values refuses
    assert batch_config_for([{"tensor_split": [1, 2]}, {"tensor_split": [3, 4]}]) is None


def test_attribute_rows_by_config_fields_not_order():
    rows = [
        {"n_gpu_layers": 16, "n_prompt": 512, "n_gen": 0},
        {"n_gpu_layers": 32, "n_prompt": 512, "n_gen": 0},
        {"n_gpu_layers": 16, "n_prompt": 0, "n_gen": 128},
        {"n_gpu_layers": 32, "n_prompt": 0, "n_gen": 128},
    ]
    contexts = [trial_row({"n_gpu_layers": 32}, 2), trial_row({"n_gpu_layers": 16}, 1)]
    attributed = attribute_rows(rows, contexts)
    # trial 1 (ngl 16) gets rows 0 and 2 even though it is the SECOND context
    assert [r["n_gpu_layers"] for r in attributed[1]] == [16, 16]
    assert [r["n_gpu_layers"] for r in attributed[2]] == [32, 32]


def test_capped_writer_truncates_once_with_marker():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "log.txt"
        writer = _CappedWriter(path, cap_bytes=100)
        writer.write("x" * 60)
        writer.write("y" * 60)  # exceeds the cap -> marker, nothing after
        writer.write("z" * 60)
        writer.close()
        text = path.read_text()
        assert "[lbl: output truncated" in text
        assert "z" not in text
        assert text.count("[lbl: output truncated") == 1


# ------------------------------------------------------------------ A2: bench trials

def test_bench_trial_completes_with_measurements(tmp_path):
    env = seed_env(tmp_path, trial_config={"n_gpu_layers": 16})
    runner = make_runner(env["config"])
    result, events = run_trial_sync(runner, env["trial_id"])

    assert result.status == "completed"
    assert result.failure_reason is None
    assert result.exit_codes == {"bench": 0}

    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        trial = get_trial(conn, env["trial_id"])
        assert trial["status"] == "completed"
        assert trial["stage_reached"] == "persist"
        assert trial["started_at"] and trial["finished_at"]
        assert trial["exit_codes"] == {"bench": 0}
        # env snapshot: allowlisted only, build commit + kernel, never PATH
        snapshot = trial["env_snapshot"]
        assert hostos.library_env(env["build_root"] / "bin").items() <= snapshot.items()
        assert snapshot["build_commit"] == "451ada150"
        assert "kernel" in snapshot
        assert "PATH" not in snapshot
        # baselines recorded by preflight (injected telemetry)
        assert trial["vram_baseline_mb"] == 100.0
        assert trial["ram_available_baseline_mb"] == 20000.0
        # command line recorded with the bench output/depth params
        assert len(trial["command_lines"]) == 1
        assert "-o jsonl" in trial["command_lines"][0]
        assert f"-d {hostos.quote_arg('0,4096,16384,32768')}" in trial["command_lines"][0]
        # measurements: 4 depths x pp/tg, raw samples
        measurements = list_measurements(conn, env["trial_id"])
        assert len(measurements) == 8
        pp = [m for m in measurements if m["metric"] == "pp_tps"]
        tg = [m for m in measurements if m["metric"] == "tg_tps"]
        assert len(pp) == 4 and len(tg) == 4
        assert {m["context_depth"] for m in measurements} == {0, 4096, 16384, 32768}
        assert all(m["samples_source"] == "raw" and m["n"] == 3 for m in measurements)
        assert pp[0]["mean"] == pytest.approx(100.1)  # samples 100.0/100.1/100.2
        assert tg[0]["mean"] == pytest.approx(30.1)
        # resource samples persisted (telemetry ran throughout)
        samples = list_resource_samples(conn, env["trial_id"])
        assert samples and all(s["trial_id"] == env["trial_id"] for s in samples)
    finally:
        conn.close()

    # exactly one bench invocation, with the right flags
    invocations = [json.loads(line) for line in env["invocation_log"].read_text().splitlines()]
    assert len(invocations) == 1
    argv = invocations[0]  # invocation log records argv without the binary path
    assert "-o" in argv and "jsonl" in argv
    assert "-ngl" in argv  # config key flowed into the command

    # event stream shape
    types = [event_type for event_type, _ in events]
    assert types.count("trial.status") >= 3  # starting -> running -> completed
    assert any(event_type == "telemetry" for event_type in types)
    assert any(event_type == "trial.log" for event_type in types)
    stages = [data.get("stage") for event_type, data in events
              if event_type == "trial.progress"]
    assert "preflight" in stages and "bench" in stages and "teardown" in stages

    # combined trial log exists under the deterministic artifacts path
    log_text = trial_log_path(env["config"], env["trial_id"]).read_text()
    assert "[bench]" in log_text


def test_bench_param_overrides_flow_through(tmp_path):
    env = seed_env(tmp_path, trial_config={"depths": [0, 4096], "n_prompt": 256,
                                           "n_gen": 64, "repetitions": 2})
    runner = make_runner(env["config"])
    result, _ = run_trial_sync(runner, env["trial_id"])
    assert result.status == "completed"
    invocations = [json.loads(line) for line in env["invocation_log"].read_text().splitlines()]
    argv = invocations[0]
    assert argv[argv.index("-d") + 1] == "0,4096"
    assert argv[argv.index("-p") + 1] == "256"
    assert argv[argv.index("-n") + 1] == "64"
    assert argv[argv.index("-r") + 1] == "2"
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        measurements = list_measurements(conn, env["trial_id"])
        assert len(measurements) == 4  # 2 depths x pp/tg
        assert all(m["n"] == 2 for m in measurements)
    finally:
        conn.close()


def test_bench_uses_main_shard_file_for_split_model(tmp_path):
    # Appendix C defect 2: -m is the main shard file, never the model directory.
    env = seed_env(tmp_path)
    model_dir = Path(env["config"].data_dir).parent / "model"
    main_shard = attach_scanned_model(env, model_dir)
    assert main_shard.endswith("m-00001-of-00002.gguf")
    runner = make_runner(env["config"])
    result, _ = run_trial_sync(runner, env["trial_id"])
    assert result.status == "completed"
    invocations = [json.loads(line) for line in env["invocation_log"].read_text().splitlines()]
    argv = invocations[0]
    assert argv[argv.index("-m") + 1] == main_shard
    assert argv[argv.index("-m") + 1] != str(model_dir)


def test_bench_uses_single_gguf_for_single_file_model(tmp_path):
    env = seed_env(tmp_path)
    model_dir = tmp_path / "single-model"
    model_dir.mkdir()
    write_gguf(model_dir / "single-model.gguf", SHARD_META, SHARD_TENSORS)
    main_shard = attach_scanned_model(env, model_dir)
    runner = make_runner(env["config"])
    result, _ = run_trial_sync(runner, env["trial_id"])
    assert result.status == "completed"
    invocations = [json.loads(line) for line in env["invocation_log"].read_text().splitlines()]
    argv = invocations[0]
    assert argv[argv.index("-m") + 1] == main_shard
    assert argv[argv.index("-m") + 1].endswith("single-model.gguf")
    assert argv[argv.index("-m") + 1] != str(model_dir)


def test_bench_failure_taxonomy(tmp_path):
    for scenario, expected in (("oom", "oom_load"), ("bad_flag", "bad_flag"),
                               ("crash", "crash")):
        env = seed_env(tmp_path / scenario, bench_scenario=scenario)
        runner = make_runner(env["config"])
        result, _ = run_trial_sync(runner, env["trial_id"])
        assert result.status == "failed", scenario
        assert result.failure_reason == expected, scenario
        conn = connect(Path(env["config"].data_dir) / "lbl.db")
        try:
            trial = get_trial(conn, env["trial_id"])
            assert trial["failure_excerpt"], scenario
        finally:
            conn.close()


def test_bench_empty_output_completes_without_measurements(tmp_path):
    env = seed_env(tmp_path, bench_scenario="empty")
    runner = make_runner(env["config"])
    result, _ = run_trial_sync(runner, env["trial_id"])
    assert result.status == "completed"
    assert result.measurements == []
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        assert list_measurements(conn, env["trial_id"]) == []
    finally:
        conn.close()


def test_cancel_running_trial_yields_cancelled(tmp_path):
    env = seed_env(tmp_path, bench_scenario="slow")
    runner = make_runner(env["config"])

    async def main():
        task = asyncio.create_task(runner.run_trial(
            {"id": env["trial_id"]}, lambda event_type, data: None))
        # wait until the child process is actually launched
        deadline = time.monotonic() + 10
        while not runner.active_pids and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert runner.active_pids
        runner.cancel(env["trial_id"])
        return await task

    result = asyncio.run(main())
    assert result.status == "cancelled"
    assert result.failure_reason == "cancelled"
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        assert get_trial(conn, env["trial_id"])["status"] == "cancelled"
    finally:
        conn.close()
    assert not runner.active_pids  # no orphans left behind


def test_trial_log_cap_truncates_with_marker(tmp_path):
    env = seed_env(tmp_path, trial_config=None)
    env["config"].trial_log_cap_mb = 0.001  # ~1 KiB cap: bench rows overflow it
    runner = make_runner(env["config"])
    result, _ = run_trial_sync(runner, env["trial_id"])
    assert result.status == "completed"
    text = trial_log_path(env["config"], env["trial_id"]).read_text()
    assert "[lbl: output truncated" in text


# ------------------------------------------------------------------ A3: batching

def seed_two_trials(tmp_path, *, config_a, config_b, bench_scenario="ok"):
    env = seed_env(tmp_path, bench_scenario=bench_scenario, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        for config in (config_a, config_b):
            insert_trial(conn, {
                "experiment_id": env["experiment_id"],
                "model_id": env["model_id"],
                "config": {"device": "ROCm0", "modules": ["throughput"], **config},
            })
    finally:
        conn.close()
    return env


def _queued_rows(env):
    from lbl.db.repo import list_trials
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        return list_trials(conn, status="queued")
    finally:
        conn.close()


def test_batch_attributes_rows_by_config(tmp_path):
    env = seed_two_trials(tmp_path, config_a={"n_gpu_layers": 16},
                          config_b={"n_gpu_layers": 32})
    runner = make_runner(env["config"])
    trials = _queued_rows(env)
    assert len(trials) == 2
    results = asyncio.run(runner.run_batch(trials, lambda event_type, data: None))

    assert [r.status for r in results] == ["completed", "completed"]
    # ONE batch invocation with the comma list for the differing axis
    invocations = [json.loads(line) for line in env["invocation_log"].read_text().splitlines()]
    assert len(invocations) == 1
    argv = invocations[0]
    assert argv[argv.index("-ngl") + 1] == "16,32"
    # every member got its own measurements (attribution by config fields)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        for result in results:
            measurements = list_measurements(conn, result.trial_id)
            assert len(measurements) == 8, result.trial_id
            trial = get_trial(conn, result.trial_id)
            assert trial["exit_codes"] == {"bench": 0}
            assert len(trial["command_lines"]) == 1  # the batch line, per member
        # telemetry samples land in every member's resource_samples
        for result in results:
            assert list_resource_samples(conn, result.trial_id)
    finally:
        conn.close()


def test_batch_under_attribution_retries_individually(tmp_path):
    # identical configs: every row matches every trial -> under-attributed ->
    # the batch is discarded and each member retried individually.
    env = seed_two_trials(tmp_path, config_a={"n_gpu_layers": 16},
                          config_b={"n_gpu_layers": 16})
    runner = make_runner(env["config"])
    results = asyncio.run(runner.run_batch(_queued_rows(env),
                                           lambda event_type, data: None))
    assert [r.status for r in results] == ["completed", "completed"]
    invocations = [json.loads(line) for line in env["invocation_log"].read_text().splitlines()]
    assert len(invocations) == 3  # batch attempt + two individual retries
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        for result in results:
            trial = get_trial(conn, result.trial_id)
            assert len(trial["command_lines"]) == 2  # batch + individual recorded
            assert len(list_measurements(conn, result.trial_id)) == 8
    finally:
        conn.close()


def test_batch_failure_retries_each_member(tmp_path):
    env = seed_two_trials(tmp_path, config_a={"n_gpu_layers": 16},
                          config_b={"n_gpu_layers": 32}, bench_scenario="oom")
    runner = make_runner(env["config"])
    results = asyncio.run(runner.run_batch(_queued_rows(env),
                                           lambda event_type, data: None))
    assert [r.status for r in results] == ["failed", "failed"]
    assert [r.failure_reason for r in results] == ["oom_load", "oom_load"]
    invocations = [json.loads(line) for line in env["invocation_log"].read_text().splitlines()]
    assert len(invocations) == 3  # batch attempt + two individual retries
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        for result in results:
            assert len(get_trial(conn, result.trial_id)["command_lines"]) == 2
    finally:
        conn.close()


def test_single_member_falls_back_to_individual_run(tmp_path):
    env = seed_env(tmp_path)
    runner = make_runner(env["config"])
    trials = _queued_rows(env)
    results = asyncio.run(runner.run_batch(trials, lambda event_type, data: None))
    assert len(results) == 1 and results[0].status == "completed"