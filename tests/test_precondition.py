"""Precondition tests (plan-m2 A5): detection ONLY. A simulated busy device
(fake llama-swap process in an injected proc root, low free-MiB source) fails
the trial ``precondition_failed`` with the offending PID/cmdline recorded;
nothing is launched and nothing is ever killed — the resident llama-swap
(PID 178469) / llama-server (PID 178580) on the real box are exactly what this
guards against, and tests use fake process files instead."""

import os
from pathlib import Path

import pytest

from fakes import make_fake_proc_root
from lbl.db import connect
from lbl.db.repo import get_trial, latest_precondition_banner
from lbl.runner.preflight import (
    PreconditionFailed,
    default_free_mb_source,
    detect_holders,
    parse_list_devices,
    preflight,
    scan_processes,
)
from m2_support import make_runner, run_trial_sync, seed_env

# ------------------------------------------------------------------ scanning

def test_scan_processes_reads_fake_proc_root(tmp_path):
    root = make_fake_proc_root(tmp_path / "proc", processes={
        4242: "/usr/bin/llama-swap -config config.yaml -listen 0.0.0.0:8011",
        4300: "llama-server -m /models/x.gguf --port 8080",
    })
    (root / "not-a-pid").mkdir()  # non-numeric entries are skipped
    procs = scan_processes(root)
    by_pid = {p["pid"]: p["cmdline"] for p in procs}
    assert set(by_pid) == {4242, 4300}
    assert by_pid[4242].startswith("/usr/bin/llama-swap")
    assert "llama-server" in by_pid[4300]


def test_scan_processes_skips_children_of_the_app(tmp_path):
    # Live-found: the watchdog saw the app's new llama-server before the runner
    # had listed its pid, and halted the queue.
    root = make_fake_proc_root(tmp_path / "proc", processes={
        4300: "llama-server -m own.gguf",
        4400: "llama-server -m foreign.gguf",
    })
    (root / "4300" / "stat").write_text(f"4300 (llama (x) server) S {os.getpid()} 1 1")
    (root / "4400" / "stat").write_text("4400 (llama-server) S 1 1 1")
    assert [p["pid"] for p in scan_processes(root)] == [4400]


def test_detect_holders_flags_swap_and_foreign_tools_but_not_own_children():
    procs = [
        {"pid": 100, "cmdline": "./llama-swap -config config.yaml"},
        {"pid": 200, "cmdline": "llama-server -m x.gguf"},
        {"pid": 300, "cmdline": "/opt/bin/llama-bench -o jsonl"},
        {"pid": 400, "cmdline": "llama-server -m own-child.gguf"},
    ]
    offenders = detect_holders(procs, own_pids={400})
    kinds = {o["pid"]: o["kind"] for o in offenders}
    assert kinds == {100: "llama-swap", 200: "llama-server", 300: "llama-bench"}
    # own pid (the lab's own child) is never an offender; unrelated procs ignored
    assert 400 not in kinds and all(o["pid"] != 400 for o in offenders)


def test_detect_holders_ignores_arguments_mentioning_tool_names():
    # Live-found false positive: a polling shell with `pgrep -x llama-bench`
    # halted the queue mid-run; the executable is argv[0], not an argument.
    procs = [
        {"pid": 500, "cmdline": "/bin/zsh -c for i in ...; pgrep -x llama-bench"},
        {"pid": 501, "cmdline": "grep llama-server /tmp/log"},
    ]
    assert detect_holders(procs, own_pids=set()) == []


def test_parse_list_devices_extracts_free_mib():
    text = ("ggml_cuda_init: found 2 ROCm devices:\n"
            "ROCm0: AMD Radeon RX 6950 XT (16368 MiB, 16336 MiB free)\n"
            "Vulkan1: AMD Ryzen 5 7600 (16105 MiB, 20 MiB free)\n")
    free = parse_list_devices(text)
    assert free == {"ROCm0": 16336.0, "Vulkan1": 20.0}


@pytest.mark.skipif(os.name == "nt", reason="Windows finds libraries next to the program")
def test_default_free_mb_source_sets_library_path(tmp_path):
    # Regression: the free-MiB probe runs --list-devices with the build's
    # LD_LIBRARY_PATH; without it dynamically linked builds fail to load and
    # the device reads as absent ("not listed by --list-devices").
    bench = tmp_path / "bench"
    env_dump = tmp_path / "env.txt"
    bench.write_text(
        "#!/bin/sh\n"
        f"printf '%s' \"$LD_LIBRARY_PATH\" > \"{env_dump}\"\n"
        "echo 'ROCm0: Fake GPU (16368 MiB, 16000 MiB free)'\n"
    )
    bench.chmod(0o755)
    free = default_free_mb_source(
        {"bench_path": str(bench), "lib_dir": "/fake/lib/dir"}, "ROCm0")
    assert free == 16000.0
    assert env_dump.read_text() == "/fake/lib/dir"


# --------------------------------------------------------------- preflight()

def test_preflight_raises_with_offenders(tmp_path):
    root = make_fake_proc_root(tmp_path / "proc", processes={
        4242: "./llama-swap -config config.yaml",
    })
    try:
        preflight(proc_root=root, gpu=None, ram=None,
                  free_mb_source=lambda device: 16336.0, device="ROCm0")
        raise AssertionError("expected PreconditionFailed")
    except PreconditionFailed as exc:
        assert "4242" in str(exc) and "llama-swap" in str(exc)
        assert exc.offenders[0]["pid"] == 4242


def test_preflight_low_free_mib_and_missing_device(tmp_path):
    root = make_fake_proc_root(tmp_path / "proc")
    try:
        preflight(proc_root=root, gpu=None, ram=None,
                  free_mb_source=lambda device: 100.0, device="ROCm0")
        raise AssertionError("expected PreconditionFailed (low free MiB)")
    except PreconditionFailed as exc:
        assert "100 MiB free" in str(exc)
    try:
        preflight(proc_root=root, gpu=None, ram=None,
                  free_mb_source=lambda device: None, device="ROCm9")
        raise AssertionError("expected PreconditionFailed (device not listed)")
    except PreconditionFailed as exc:
        assert "not listed" in str(exc)


def test_preflight_records_baselines(tmp_path):
    root = make_fake_proc_root(tmp_path / "proc")

    class Fixed:
        def __init__(self, value):
            self.value = value

        def read(self):
            return self.value

    baselines = preflight(proc_root=root, gpu=Fixed({"vram_used_mb": 100.0}),
                          ram=Fixed({"ram_available_mb": 20000.0}),
                          free_mb_source=lambda device: 16336.0, device="ROCm0")
    assert baselines == {"vram_baseline_mb": 100.0, "ram_available_baseline_mb": 20000.0}


# ------------------------------------------------------------ runner level

def test_trial_fails_precondition_when_device_busy(tmp_path):
    env = seed_env(tmp_path)
    # A fake llama-swap appears in the injected proc root: detection only.
    make_fake_proc_root(env["config"].proc_root, processes={
        4242: "./llama-swap -config config.yaml -listen 0.0.0.0:8011",
    })
    runner = make_runner(env["config"])
    result, events = run_trial_sync(runner, env["trial_id"])

    assert result.status == "failed"
    assert result.failure_reason == "precondition_failed"
    assert "4242" in (result.failure_excerpt or "")
    assert result.stage_reached == "preflight"
    # nothing launched: no bench/server invocation was ever made
    assert not env["invocation_log"].exists()
    assert not runner.active_pids

    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        trial = get_trial(conn, env["trial_id"])
        assert trial["status"] == "failed"
        assert trial["failure_reason"] == "precondition_failed"
        # the banner the API/UI shows carries the offending PID/cmdline
        banner = latest_precondition_banner(conn)
        assert banner is not None
        assert banner["trial_id"] == env["trial_id"]
        assert "4242" in banner["detail"]
    finally:
        conn.close()


def test_trial_fails_precondition_on_low_free_mib(tmp_path):
    env = seed_env(tmp_path)
    runner = make_runner(env["config"], free_mb=100.0)  # below MIN_FREE_MB
    result, _ = run_trial_sync(runner, env["trial_id"])
    assert result.status == "failed"
    assert result.failure_reason == "precondition_failed"
    assert "100 MiB free" in (result.failure_excerpt or "")
    assert not env["invocation_log"].exists()