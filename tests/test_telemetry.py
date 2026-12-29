"""Telemetry tests (plan-m2 A7, deliverable 5): sysfs card selection by PCI id
(never enumeration order), hwmon label mapping and unit conversion, meminfo RAM
source, child-tree memory from fake proc status files, and the sampler with
phase tags + ram_pressure_abort (floor and swap-delta). Missing metrics are
None, never trial failures. All sources injected: no live sysfs/proc reads."""

import asyncio
import os
from pathlib import Path

import pytest

from fakes import MEMINFO_FIXTURE, make_fake_proc_root, make_fake_sysfs
from lbl.core.meminfo import parse_meminfo
from lbl.runner.telemetry import (
    AmdSysfsTelemetry,
    ProcRamSource,
    TelemetrySampler,
    _status_mem,
    child_tree_memory,
)
from m2_support import FakeGpuTelemetry, FakeRamSource

VRAM_USED_BYTES = 17101434880  # what the fake sysfs cards report


def _dead_pid() -> int:
    """A pid guaranteed not to exist (for the gone-process case)."""
    for pid in range(999999, 900000, -1):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return pid
    raise RuntimeError("no dead pid found")


# ------------------------------------------------------------------- meminfo

def test_parse_meminfo_fixture():
    parsed = parse_meminfo(MEMINFO_FIXTURE)
    assert parsed["MemAvailable"] == 19264200
    assert parsed["SwapTotal"] - parsed["SwapFree"] == 31935484


def test_proc_ram_source_from_fake_meminfo(tmp_path):
    root = make_fake_proc_root(tmp_path / "proc", meminfo=MEMINFO_FIXTURE)
    ram = ProcRamSource(root)
    read = ram.read()
    assert read["ram_available_mb"] == pytest.approx(19264200 / 1024, abs=0.1)
    assert read["swap_used_mb"] == pytest.approx(31935484 / 1024, abs=0.1)


def test_proc_ram_source_missing_file_is_none(tmp_path):
    ram = ProcRamSource(tmp_path / "no-such-proc")
    assert ram.read() == {"ram_available_mb": None, "swap_used_mb": None}


# ------------------------------------------------------------- sysfs (GPU)

def test_sysfs_selects_dgpu_by_pci_id_not_order(tmp_path):
    # make_fake_sysfs lists card0 = iGPU (0x164e) FIRST; the dGPU is card1.
    # Give the iGPU distinguishable values so selection by PCI id is proven.
    root = make_fake_sysfs(tmp_path / "sysfs")
    # card0 (iGPU, listed first) gets a distinguishable value: if enumeration
    # order won, the reading would be ~0.0 MiB instead of the dGPU's ~16309.
    (root / "card0" / "device" / "mem_info_vram_used").write_text("111\n")
    read = AmdSysfsTelemetry(root, device_id="0x73a5").read()
    assert read["vram_used_mb"] == pytest.approx(VRAM_USED_BYTES / (1024 * 1024), abs=0.1)


def test_sysfs_hwmon_labels_and_units(tmp_path):
    root = make_fake_sysfs(tmp_path / "sysfs")
    read = AmdSysfsTelemetry(root, device_id="0x73a5").read()
    assert read["gpu_util_pct"] == 37
    assert read["gpu_clock_mhz"] == pytest.approx(1000.0)   # sclk Hz -> MHz
    assert read["mem_clock_mhz"] == pytest.approx(96.0)     # mclk
    assert read["power_w"] == pytest.approx(88.0)           # µW -> W
    assert read["temp_edge_c"] == pytest.approx(61.0)       # m°C -> °C
    assert read["temp_junction_c"] == pytest.approx(71.0)
    assert read["fan_rpm"] == 1050


def test_sysfs_missing_metrics_are_none_not_failure(tmp_path):
    root = make_fake_sysfs(tmp_path / "sysfs", hwmon=False)
    read = AmdSysfsTelemetry(root, device_id="0x73a5").read()
    assert read["vram_used_mb"] is not None      # vram files exist
    assert read["power_w"] is None               # no hwmon: None, never a failure
    assert read["temp_edge_c"] is None
    assert read["gpu_clock_mhz"] is None
    missing = AmdSysfsTelemetry(tmp_path / "no-such-sysfs", device_id="0x73a5").read()
    assert all(value is None for value in missing.values())
    wrong_id = AmdSysfsTelemetry(root, device_id="0xdead").read()
    assert all(value is None for value in wrong_id.values())


def _add_card(root, name, vendor, vram_gib):
    device = root / name / "device"
    device.mkdir(parents=True)
    (device / "vendor").write_text(vendor + "\n")
    (device / "device").write_text("0x0001\n")
    (device / "mem_info_vram_total").write_text(f"{int(vram_gib * 1024 ** 3)}\n")
    (device / "mem_info_vram_used").write_text(f"{int(vram_gib * 1024)}\n")


def _picked(root):
    found = AmdSysfsTelemetry(root)._find_device_dir()
    return found.parent.name if found else None


def test_sysfs_without_id_takes_the_largest_amd_card(tmp_path):
    _add_card(tmp_path, "card0", "0x1002", 0.5)  # the processor's own graphics
    _add_card(tmp_path, "card1", "0x1002", 8)
    _add_card(tmp_path, "card2", "0x1002", 16)
    assert _picked(tmp_path) == "card2"


def test_sysfs_without_id_reads_nothing_beside_an_nvidia_card(tmp_path):
    _add_card(tmp_path, "card0", "0x1002", 8)
    nvidia = tmp_path / "card1" / "device"
    nvidia.mkdir(parents=True)
    (nvidia / "vendor").write_text("0x10de\n")  # its driver has no memory files
    assert _picked(tmp_path) is None


def test_sysfs_without_id_ignores_small_and_other_vendors(tmp_path):
    _add_card(tmp_path, "card0", "0x1002", 0.5)
    _add_card(tmp_path, "card1", "0x8086", 16)
    assert _picked(tmp_path) is None
    read = AmdSysfsTelemetry(tmp_path).read()
    assert all(value is None for value in read.values())


# -------------------------------------------------------- child tree memory

def test_status_mem_and_child_tree_from_fake_proc(tmp_path):
    root = make_fake_proc_root(tmp_path / "proc", processes={os.getpid(): "pytest"})
    (root / str(os.getpid()) / "status").write_text(
        "Name:\tpytest\nVmRSS:\t204800 kB\nVmSwap:\t10240 kB\n")
    rss, swap = _status_mem(os.getpid(), root)
    assert rss == pytest.approx(200.0)
    assert swap == pytest.approx(10.0)
    # psutil PPid walk over the real pid; fake status files supply the values
    tree = child_tree_memory(os.getpid(), root)
    assert tree is not None
    assert tree[0] >= 200.0 and tree[1] >= 10.0
    assert child_tree_memory(_dead_pid(), root) is None  # no such process


# ------------------------------------------------------------------ sampler

def test_sampler_collects_phase_tagged_samples():
    gpu = FakeGpuTelemetry({"vram_used_mb": 100.0, "vram_free_mb": 16000.0,
                            "gpu_util_pct": 37})
    ram = FakeRamSource({"ram_available_mb": 20000.0, "swap_used_mb": 0.0})
    sampler = TelemetrySampler(gpu=gpu, ram=ram, interval_hz=20.0)
    sampler.phase = "bench"
    sample = sampler.collect()
    assert sample["phase"] == "bench"
    assert isinstance(sample["t_offset_ms"], int) and sample["t_offset_ms"] >= 0
    assert sample["vram_used_mb"] == 100.0
    assert sample["ram_available_mb"] == 20000.0
    assert sample["child_rss_mb"] is None  # pid not set yet
    assert sampler.ram_pressure() is None


def test_sampler_run_loop_stops_and_tags_phases():
    gpu = FakeGpuTelemetry({"vram_used_mb": 100.0})
    ram = FakeRamSource({"ram_available_mb": 20000.0, "swap_used_mb": 0.0})
    sampler = TelemetrySampler(gpu=gpu, ram=ram, interval_hz=50.0)
    samples: list[dict] = []

    async def main():
        stop = asyncio.Event()
        task = asyncio.create_task(
            sampler.run(samples.append, lambda reason: None, stop))
        await asyncio.sleep(0.15)
        stop.set()
        await task

    asyncio.run(main())
    assert len(samples) >= 2
    assert all("t_offset_ms" in s for s in samples)


def test_ram_pressure_floor_abort():
    gpu = FakeGpuTelemetry({"vram_used_mb": 100.0})
    ram = FakeRamSource({"ram_available_mb": 500.0, "swap_used_mb": 0.0})
    sampler = TelemetrySampler(gpu=gpu, ram=ram, floor_mb=1024.0)
    sampler.collect()
    reason = sampler.ram_pressure()
    assert reason is not None and "floor" in reason


def test_ram_pressure_swap_delta_abort():
    gpu = FakeGpuTelemetry({"vram_used_mb": 100.0})
    ram = FakeRamSource([
        {"ram_available_mb": 20000.0, "swap_used_mb": 0.0},    # note_baseline
        {"ram_available_mb": 20000.0, "swap_used_mb": 600.0},  # grew > 512
    ])
    sampler = TelemetrySampler(gpu=gpu, ram=ram, swap_delta_mb=512.0)
    sampler.note_baseline()
    sampler.collect()
    reason = sampler.ram_pressure()
    assert reason is not None and "swap" in reason


def test_runner_aborts_trial_on_ram_pressure(tmp_path):
    # End-to-end: bench child running (slow scenario) while MemAvailable drops
    # below the floor -> ram_pressure_abort, child killed, trial failed fast.
    from lbl.db import connect
    from lbl.db.repo import get_trial
    from m2_support import make_runner, run_trial_sync, seed_env

    env = seed_env(tmp_path, bench_scenario="slow")
    ram_script = [
        {"ram_available_mb": 20000.0, "swap_used_mb": 0.0},  # preflight
        {"ram_available_mb": 20000.0, "swap_used_mb": 0.0},  # note_baseline
        {"ram_available_mb": 500.0, "swap_used_mb": 0.0},    # first sample
    ]
    runner = make_runner(env["config"], ram_script=ram_script)
    result, _ = run_trial_sync(runner, env["trial_id"])

    assert result.status == "failed"
    assert result.failure_reason == "ram_pressure_abort"
    assert "MemAvailable" in (result.failure_excerpt or "")
    assert not runner.active_pids  # child group killed cleanly
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        trial = get_trial(conn, env["trial_id"])
        assert trial["status"] == "failed"
        assert trial["failure_reason"] == "ram_pressure_abort"
    finally:
        conn.close()