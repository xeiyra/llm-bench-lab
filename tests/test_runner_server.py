"""Server-stage lifecycle tests (plan-m2 A4/A8): fake llama-server scenarios
covering healthy launch + /health poll, OOM-before-health, early exit, SIGTERM-
ignoring hang (SIGKILL after grace), start timeout, the baseline-return check
(-> needs_recovery + system.alert) and cancellation mid-server-stage. All
offline: fake binaries, injected telemetry, no real server ever binds a real
model or GPU. M2 ships the server stage lifecycle only; measurements are M3.
"""

import asyncio
import json
import time
from pathlib import Path

from fakes import SHARD_META, SHARD_TENSORS, write_gguf
from lbl.db import connect
from lbl.db.repo import get_setting, get_trial
from m2_support import attach_scanned_model, make_runner, run_trial_sync, seed_env

SERVER_MODULES = ["server_latency"]  # any non-throughput module triggers the stage


def _run(env, **runner_kwargs):
    runner = make_runner(env["config"], **runner_kwargs)
    return runner, run_trial_sync(runner, env["trial_id"])


def test_server_ready_lifecycle_completes(tmp_path):
    env = seed_env(tmp_path, modules=SERVER_MODULES, with_pidfile=True)
    runner, (result, events) = _run(env)

    assert result.status == "completed"
    assert result.failure_reason is None
    assert result.exit_codes == {"server": 0}

    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        trial = get_trial(conn, env["trial_id"])
        assert trial["status"] == "completed"
        assert trial["stage_reached"] == "persist"
        assert trial["exit_codes"] == {"server": 0}
        # server log path recorded; combined trial log exists
        assert trial["server_log_path"].endswith("server.log")
        assert Path(trial["server_log_path"]).is_file()
        # baseline check ran and VRAM returned to baseline: no needs_recovery
        assert not get_setting(conn, "needs_recovery")
    finally:
        conn.close()

    # bench skipped for server-module trials (SPEC 5.4 step 3): ONE invocation
    invocations = [json.loads(line)
                   for line in env["invocation_log"].read_text().splitlines()]
    assert len(invocations) == 1
    argv = invocations[0]
    assert "--port" in argv and "-o" not in argv  # server flags, not bench flags
    assert "--metrics" in argv

    # the fake server wrote its pid to the baked pidfile; group is gone (no orphans)
    pid = int(env["pidfile"].read_text())
    time.sleep(0.05)
    assert not runner.active_pids
    _assert_dead(pid)

    stages = [data.get("stage") for event_type, data in events
              if event_type == "trial.progress"]
    assert "server" in stages


def test_server_uses_main_shard_file_for_split_model(tmp_path):
    # Appendix C defect 2: -m is the main shard file, never the model directory.
    env = seed_env(tmp_path, modules=SERVER_MODULES)
    model_dir = Path(env["config"].data_dir).parent / "model"
    main_shard = attach_scanned_model(env, model_dir)
    assert main_shard.endswith("m-00001-of-00002.gguf")
    _, (result, _) = _run(env)
    assert result.status == "completed"
    invocations = [json.loads(line)
                   for line in env["invocation_log"].read_text().splitlines()]
    argv = invocations[0]
    assert argv[argv.index("-m") + 1] == main_shard
    assert argv[argv.index("-m") + 1] != str(model_dir)


def test_server_uses_single_gguf_for_single_file_model(tmp_path):
    env = seed_env(tmp_path, modules=SERVER_MODULES)
    model_dir = tmp_path / "single-model"
    model_dir.mkdir()
    write_gguf(model_dir / "single-model.gguf", SHARD_META, SHARD_TENSORS)
    main_shard = attach_scanned_model(env, model_dir)
    _, (result, _) = _run(env)
    assert result.status == "completed"
    invocations = [json.loads(line)
                   for line in env["invocation_log"].read_text().splitlines()]
    argv = invocations[0]
    assert argv[argv.index("-m") + 1] == main_shard
    assert argv[argv.index("-m") + 1].endswith("single-model.gguf")
    assert argv[argv.index("-m") + 1] != str(model_dir)


def test_server_oom_before_health_is_oom_load(tmp_path):
    env = seed_env(tmp_path, modules=SERVER_MODULES, server_scenario="oom_before_health")
    _, (result, _) = _run(env)
    assert result.status == "failed"
    assert result.failure_reason == "oom_load"
    assert "out of memory" in (result.failure_excerpt or "").lower()
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        assert get_trial(conn, env["trial_id"])["failure_reason"] == "oom_load"
    finally:
        conn.close()


def test_server_early_exit_is_crash(tmp_path):
    env = seed_env(tmp_path, modules=SERVER_MODULES, server_scenario="early_exit")
    _, (result, _) = _run(env)
    assert result.status == "failed"
    assert result.failure_reason == "crash"  # exit 3, no OOM/bad-flag needle
    assert "exited early" in (result.failure_excerpt or "")


def test_server_hang_after_healthy_is_hang_timeout(tmp_path):
    # fake server ignores SIGTERM: runner SIGKILLs after the grace period (0.5s
    # injected by make_test_config) and classifies hang_timeout.
    env = seed_env(tmp_path, modules=SERVER_MODULES, server_scenario="hang",
                   with_pidfile=True)
    runner, (result, _) = _run(env)
    assert result.status == "failed"
    assert result.failure_reason == "hang_timeout"
    assert not runner.active_pids
    pid = int(env["pidfile"].read_text())
    time.sleep(0.05)
    _assert_dead(pid)  # SIGKILLed: process group gone, no orphans


def test_server_never_ready_is_server_start_timeout(tmp_path):
    env = seed_env(tmp_path, modules=SERVER_MODULES, server_scenario="never_ready",
                   config_overrides={"server_start_timeout_s": 1})
    runner, (result, _) = _run(env)
    assert result.status == "failed"
    assert result.failure_reason == "server_start_timeout"
    assert not runner.active_pids  # SIGTERM during teardown reaped the sleeper


def test_baseline_not_returned_sets_needs_recovery_and_alerts(tmp_path):
    # Scripted VRAM: preflight baseline read = 100 MiB, every later read = 15 GB
    # (does not return to baseline within tolerance) -> needs_recovery flag and
    # a system.alert. The trial itself still completes (M2: flag halts the queue,
    # it does not fail the trial).
    gpu_script = [
        {"vram_used_mb": 100.0, "vram_free_mb": 16000.0},
        {"vram_used_mb": 15000.0, "vram_free_mb": 1000.0},
    ]
    env = seed_env(tmp_path, modules=SERVER_MODULES)
    runner = make_runner(env["config"], gpu_script=gpu_script)
    result, events = run_trial_sync(runner, env["trial_id"])

    assert result.status == "completed"
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        assert bool(get_setting(conn, "needs_recovery"))
        trial = get_trial(conn, env["trial_id"])
        assert trial["vram_baseline_mb"] == 100.0  # baseline recorded from read 1
    finally:
        conn.close()
    alerts = [data for event_type, data in events if event_type == "system.alert"]
    assert alerts and alerts[0]["kind"] == "needs_recovery"
    assert alerts[0]["trial_id"] == env["trial_id"]


def test_cancel_running_server_trial_yields_cancelled(tmp_path):
    # A8: cancel mid-server-stage -> cancelled, process group killed, no orphans.
    env = seed_env(tmp_path, modules=SERVER_MODULES, server_scenario="never_ready")
    runner = make_runner(env["config"])

    async def main():
        task = asyncio.create_task(runner.run_trial(
            {"id": env["trial_id"]}, lambda event_type, data: None))
        deadline = time.monotonic() + 10
        while not runner.active_pids and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert runner.active_pids
        runner.cancel(env["trial_id"])
        return await task

    result = asyncio.run(main())
    assert result.status == "cancelled"
    assert result.failure_reason == "cancelled"
    assert not runner.active_pids
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        assert get_trial(conn, env["trial_id"])["status"] == "cancelled"
    finally:
        conn.close()


def _assert_dead(pid: int) -> None:
    import os
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    raise AssertionError(f"pid {pid} still alive (orphan)")