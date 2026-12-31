"""Shared M2 test scaffolding (plan-m2): trial environments over fake builds.

Everything here is offline: fake runnable binaries (fakes.py), injected
proc/sysfs roots, scripted telemetry. Nothing touches the resident
llama-swap/llama-server processes or any real GPU compute; the runner's
process scan, telemetry and free-MiB sources are injected per test.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fakes import make_fake_build, make_synthetic_model_dir
from lbl.config import Config
from lbl.core import hostos
from lbl.core.capability import CANONICAL_FLAGS, TOOLS
from lbl.db import bootstrap, connect
from lbl.db.repo import (
    create_experiment,
    get_trial,
    insert_trial,
    update_trial,
    upsert_build,
    upsert_model,
)
from lbl.runner.local import LocalRunner
from lbl.services.models import scan_model_dir

# Device table shape as stored in builds.devices (is_igpu per plan-m1 rule).
DEVICE_TABLE = [
    {"device": "ROCm0", "description": "AMD Radeon RX 6950 XT",
     "vram_mb": 16368, "free_mb": 16336, "is_igpu": False},
    {"device": "Vulkan1", "description": "AMD Ryzen 5 7600 6-Core Processor",
     "vram_mb": 16105, "free_mb": 16071, "is_igpu": True},
]


class FakeGpuTelemetry:
    """Scripted GPU readings for tests: a fixed dict, or a list popped per read
    (last entry repeats once exhausted)."""

    def __init__(self, script: dict[str, Any] | list[dict[str, Any]] | None = None):
        self._fixed = dict(script) if isinstance(script, dict) else {}
        self._steps = [dict(s) for s in script] if isinstance(script, list) else None
        self.reads = 0

    def read(self) -> dict[str, Any]:
        self.reads += 1
        if self._steps is not None:
            return dict(self._steps[min(self.reads - 1, len(self._steps) - 1)])
        return dict(self._fixed)


class FakeRamSource:
    """Scripted RAM readings for tests (same shape as ProcRamSource)."""

    def __init__(self, script: dict[str, Any] | list[dict[str, Any]] | None = None):
        self._fixed = dict(script) if isinstance(script, dict) else {}
        self._steps = [dict(s) for s in script] if isinstance(script, list) else None
        self.reads = 0

    def read(self) -> dict[str, Any]:
        self.reads += 1
        if self._steps is not None:
            return dict(self._steps[min(self.reads - 1, len(self._steps) - 1)])
        return dict(self._fixed)


def full_capabilities() -> dict[str, dict[str, bool]]:
    """Modern-build inventory: every canonical key present on every tool."""
    return {tool: {key: True for key in CANONICAL_FLAGS} for tool in TOOLS}


def make_test_config(tmp_path: Path, **overrides: Any) -> Config:
    """Config with fake injectable roots and short timings (suite stays < 60s)."""
    (tmp_path / "proc").mkdir(parents=True, exist_ok=True)
    defaults: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "proc_root": str(tmp_path / "proc"),
        "sysfs_root": str(tmp_path / "sysfs"),
        "telemetry_interval_hz": 20.0,
        "server_start_timeout_s": 10,
        "server_stop_grace_s": 0.5,
    }
    defaults.update(overrides)
    return Config(**defaults)


def seed_build(conn, root: Path, *, label: str = "fake-build",
               capabilities: dict[str, dict[str, bool]] | None = None,
               devices: list[dict[str, Any]] | None = None) -> int:
    """Register a fake build row directly (no capability scan; scenarios are
    baked into the binaries by the caller)."""
    bin_dir = root / "bin"
    return upsert_build(conn, {
        "label": label,
        "root_dir": str(root),
        "bin_dir": str(bin_dir),
        "lib_dir": str(bin_dir),
        "server_path": str(bin_dir / hostos.program_file("llama-server")),
        "bench_path": str(bin_dir / hostos.program_file("llama-bench")),
        "perplexity_path": str(bin_dir / hostos.program_file("llama-perplexity")),
        "git_commit": "451ada150",
        "backend": "rocm",
        "version_string": "1.2.0-dev (build 13385, commit 451ada150)",
        "devices": DEVICE_TABLE if devices is None else devices,
        "capabilities": full_capabilities() if capabilities is None else capabilities,
        "capability_hash": "sha256:fake",
        "build_flags": {"layout": "bin"},
    })


def seed_model(conn, tmp_path: Path) -> int:
    model_dir = make_synthetic_model_dir(tmp_path / "model")
    return upsert_model(conn, {"path": str(model_dir)})


def attach_scanned_model(env: dict[str, Any], model_dir: Path) -> str:
    """Scan ``model_dir``, register its row and point env's trial at it; returns
    the main shard path llama.cpp's ``-m`` must receive."""
    scanned = scan_model_dir(model_dir)
    assert scanned is not None and scanned["shard_paths"]
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        model_id = upsert_model(conn, scanned)
        if env.get("trial_id"):
            update_trial(conn, env["trial_id"], {"model_id": model_id})
    finally:
        conn.close()
    return scanned["shard_paths"][0]


def seed_trial(conn, *, build_id: int, model_id: int, modules: list[str] | None = None,
               config: dict[str, Any] | None = None, device: str = "ROCm0") -> dict[str, Any]:
    """Experiment + one trial (queued) over the seeded build/model."""
    experiment_id = create_experiment(conn, {
        "name": "m2-test",
        "description": "",
        "model_ids": [model_id],
        "build_id": build_id,
        "modules": list(modules or []),
        "devices": [device],
    })
    trial_config: dict[str, Any] = {"device": device, "modules": list(modules or ["throughput"])}
    if config:
        trial_config.update(config)
    trial_id = insert_trial(conn, {
        "experiment_id": experiment_id, "model_id": model_id, "config": trial_config,
    })
    return {"experiment_id": experiment_id, "model_id": model_id, "trial_id": trial_id}


def make_runner(config: Config, *, gpu_script: Any = None, ram_script: Any = None,
                process_scan: Any = None, free_mb: float | None = 16336.0,
                child_mem: tuple[float, float] | None = (12.0, 0.0)) -> LocalRunner:
    """LocalRunner with every live source injected (hermetic, offline)."""
    return LocalRunner(
        config, Path(config.data_dir) / "lbl.db",
        gpu_telemetry=FakeGpuTelemetry(gpu_script if gpu_script is not None
                                       else {"vram_used_mb": 100.0, "vram_free_mb": 16000.0}),
        ram_source=FakeRamSource(ram_script if ram_script is not None
                                 else {"ram_available_mb": 20000.0, "swap_used_mb": 0.0}),
        process_scan=process_scan if process_scan is not None else (lambda: []),
        free_mb_source=(lambda device: free_mb) if free_mb is not None else None,
        child_mem=(lambda pid: child_mem) if child_mem is not None else None,
    )


def run_trial_sync(runner: LocalRunner, trial_id: int, on_event: Any = None
                   ) -> tuple[Any, list[tuple[str, dict[str, Any]]]]:
    """Run one trial on a fresh loop; returns (TrialResult, collected events)."""
    events: list[tuple[str, dict[str, Any]]] = []

    def callback(event_type: str, data: dict[str, Any]) -> None:
        events.append((event_type, data))

    conn = connect(runner.db_path)
    try:
        trial = get_trial(conn, trial_id)
    finally:
        conn.close()
    assert trial is not None
    result = asyncio.run(runner.run_trial(trial, on_event or callback))
    return result, events


def trial_log_path(config: Config, trial_id: int) -> Path:
    return Path(config.data_dir) / "artifacts" / str(trial_id) / "trial.log"


def seed_env(tmp_path: Path, *, bench_scenario: str = "ok", server_scenario: str = "ready",
             capabilities: dict[str, dict[str, bool]] | None = None,
             modules: list[str] | None = None, trial_config: dict[str, Any] | None = None,
             label: str = "fake-build", with_trial: bool = True,
             config_overrides: dict[str, Any] | None = None,
             with_pidfile: bool = False,
             server_script: dict[str, Any] | None = None) -> dict[str, Any]:
    """One call for the common setup: bootstrapped db, fake build, model,
    experiment and (optionally) one queued trial. Returns ids + paths + config.
    M3: ``server_script`` is written to the fake server's per-request script
    file (re-read on every request); ``request_log`` captures request bodies."""
    config = make_test_config(tmp_path, **(config_overrides or {}))
    config.data_dir.mkdir(parents=True, exist_ok=True)
    invocation_log = tmp_path / "invocations.jsonl"
    pidfile = tmp_path / "server.pid" if with_pidfile else None
    script_file = tmp_path / "server_script.json"
    request_log = tmp_path / "requests.jsonl"
    if server_script is not None:
        script_file.write_text(json.dumps(server_script))
    build_root = make_fake_build(tmp_path / "build", bench_scenario=bench_scenario,
                                 server_scenario=server_scenario, invocation_log=invocation_log,
                                 pidfile=pidfile, server_script_file=script_file,
                                 request_log=request_log)
    conn = connect(Path(config.data_dir) / "lbl.db")
    try:
        bootstrap(conn)
        build_id = seed_build(conn, build_root, label=label, capabilities=capabilities)
        model_id = seed_model(conn, tmp_path)
        ids = (seed_trial(conn, build_id=build_id, model_id=model_id,
                          modules=modules, config=trial_config) if with_trial
               else {"experiment_id": create_experiment(conn, {
                   "name": "m2-test", "description": "", "model_ids": [model_id],
                   "build_id": build_id, "modules": list(modules or []),
                   "devices": ["ROCm0"]}), "model_id": model_id, "trial_id": None})
    finally:
        conn.close()
    return {"config": config, "build_id": build_id, "model_id": model_id,
            "invocation_log": invocation_log, "build_root": build_root,
            "pidfile": pidfile, "server_script": script_file,
            "request_log": request_log, **ids}


def read_requests(env: dict[str, Any]) -> list[dict[str, Any]]:
    """Captured fake-server requests (path + json body), in arrival order."""
    path = env.get("request_log")
    if not path or not Path(path).is_file():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]