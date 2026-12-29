"""Server process lifecycle + stage machinery (S6, audit finding ST-3).

Split out of runner.local: the server stage (launch, /health poll, module run,
group teardown, baseline-return check), process-group handling, stream pumping
and the staged-pruning/budget checks the server stage runs. Orchestration
(_pipeline/_finalize) stays in local.py as the deep interface; failure
classification lives in runner.failure, output machinery in runner.triallog.

Functions take explicit dependencies (config, children, db_path, gpu) in the
house injection style (preflight precedent); nothing here imports the runner
module, so the dependency stays one-way: local -> lifecycle.
"""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import time
from importlib import import_module
from pathlib import Path
from typing import Any, Iterable

import httpx

from .. import llamacpp
from .. import placement as placement_mod
from ..benchmarks import (
    MODULE_NAMES,
    SERVER_MODULE_ORDER,
    ModuleOutcome,
    metric_value,
    server_latency,
    telemetry_values,
)
from ..config import Config
from ..db import connect
from ..db.repo import RESOURCE_SAMPLE_CAP, list_resource_samples, set_setting, update_trial
from ..optimizer.pruning import effective_constraints, violated_constraints
from .base import EventCallback, _Context, _StageOutcome
from .failure import _StderrDigest, classify_failure
from .telemetry import TelemetrySampler
from .triallog import MB, _CappedWriter, _TrialLog

# Health probe cadence + group teardown grace (SPEC 5.4 steps 3-4).
HEALTH_POLL_INTERVAL_S = 1.0
HEALTH_PROBE_TIMEOUT_S = 2.0
TEARDOWN_WAIT_S = 5.0

# Server teardown: VRAM must return within this tolerance of the preflight
# baseline, else needs_recovery (SPEC 5.4 step 4).
BASELINE_RETURN_TOLERANCE_MB = 256.0
BASELINE_SETTLE_S = 1.0

# Server-stage module registry, derived from benchmarks.SERVER_MODULE_ORDER
# (SPEC §5.4 step 4): a module added there plus its benchmarks submodule flows
# in here automatically; a missing submodule fails at import, never mid-trial.
_SERVER_MODULES = {name: import_module(f"..benchmarks.{name}", "lbl.runner")
                   for name in SERVER_MODULE_ORDER}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_group(pid: int, sig: signal.Signals) -> None:
    """Signal the child's process group (children are started in their own
    session, so pgid == leader pid). Foreign processes are never signalled."""
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def escalate_kill(proc: asyncio.subprocess.Process, grace_s: float) -> None:
    _signal_group(proc.pid, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and _pid_alive(proc.pid):
        time.sleep(0.05)
    if _pid_alive(proc.pid):
        _signal_group(proc.pid, signal.SIGKILL)



def abort_kill(children: dict[int, asyncio.subprocess.Process], trial_id: int, grace_s: float) -> None:
    """Ram-pressure abort kill: wait briefly for the trial's child to be
    registered (the sampler's first sample can race the launch), then
    escalate SIGTERM -> SIGKILL on the process group."""
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        proc = children.get(trial_id)
        if proc is not None:
            escalate_kill(proc, grace_s)
            return
        time.sleep(0.02)



async def launch(trial_id: int, argv: list[str], env: dict[str, str],
                 children: dict[int, asyncio.subprocess.Process]) -> asyncio.subprocess.Process:
    """Start a child in its own session (process group) so cancel/teardown
    can signal the whole tree. Streams are pumped by the calling stage —
    never read from two tasks."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        stdin=asyncio.subprocess.DEVNULL,
        env=env,
        start_new_session=True,
    )
    children[trial_id] = proc
    return proc



async def pump(stream, *, writers: Iterable[_CappedWriter] = (),
               log: _TrialLog, rows: list[dict[str, Any]] | None = None,
               digest: _StderrDigest | None = None) -> None:
    """Drain one stream to completion: capped writers, batched log lines,
    optional JSONL row collection and stderr digest. Always drains (no
    deadlock on full pipe buffers)."""
    pending = ""
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        text = chunk.decode("utf-8", "replace")
        for writer in writers:
            writer.write(text)
        log.chunk(text)
        if digest is not None:
            digest.add(text)
        if rows is not None:
            pending += text
            while "\n" in pending:
                line, pending = pending.split("\n", 1)
                row = llamacpp.parse_bench_row(line)
                if row is not None:
                    rows.append(row)
    if rows is not None and pending.strip():
        row = llamacpp.parse_bench_row(pending)
        if row is not None:
            rows.append(row)
    log.flush()



async def wait_healthy(proc: asyncio.subprocess.Process, port: int,
                       timeout_s: float) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=HEALTH_PROBE_TIMEOUT_S) as client:
        while time.monotonic() < deadline:
            if proc.returncode is not None or not _pid_alive(proc.pid):
                return False, "early-exit"
            try:
                response = await client.get(f"http://127.0.0.1:{port}/health")
                if response.status_code == 200:
                    return True, ""
            except httpx.HTTPError:
                pass
            await asyncio.sleep(HEALTH_POLL_INTERVAL_S)
    return False, "timeout"



async def terminate_group(proc: asyncio.subprocess.Process,
                          grace_s: float) -> tuple[int | None, bool]:
    """SIGTERM, then SIGKILL after the grace period. Returns (exit_code,
    needed_sigkill); exit_code None when the group could not be reaped."""
    _signal_group(proc.pid, signal.SIGTERM)
    try:
        exit_code = await asyncio.wait_for(proc.wait(),
                                           timeout=grace_s)
        return exit_code, False
    except asyncio.TimeoutError:
        _signal_group(proc.pid, signal.SIGKILL)
        try:
            return await asyncio.wait_for(proc.wait(), timeout=TEARDOWN_WAIT_S), True
        except asyncio.TimeoutError:
            return None, True



async def ensure_group_dead(children: dict[int, asyncio.subprocess.Process], trial_id: int) -> None:
    proc = children.pop(trial_id, None)
    if proc is None or proc.returncode is not None:
        return
    _signal_group(proc.pid, signal.SIGKILL)
    try:
        await asyncio.wait_for(proc.wait(), timeout=TEARDOWN_WAIT_S)
    except asyncio.TimeoutError:
        pass  # unkillable residue: baseline check flags needs_recovery



async def baseline_check(ctx: _Context, on_event: EventCallback, gpu: Any,
                         db_path: Path) -> None:
    baseline = ctx.row.get("vram_baseline_mb")
    if baseline is None:
        return  # telemetry unavailable: nothing to compare (never a failure)
    await asyncio.sleep(BASELINE_SETTLE_S)
    used = (gpu.read() or {}).get("vram_used_mb")
    if used is None or used <= baseline + BASELINE_RETURN_TOLERANCE_MB:
        return
    conn = connect(db_path)
    try:
        set_setting(conn, "needs_recovery", True)
    finally:
        conn.close()
    on_event("system.alert", {
        "kind": "needs_recovery", "trial_id": ctx.trial_id,
        "message": (f"VRAM did not return to baseline after trial {ctx.trial_id}: "
                    f"{used:.0f} MiB vs baseline {baseline:.0f} MiB"),
    })



def update_status_running(ctx: _Context, on_event: EventCallback, db_path: Path) -> None:
    conn = connect(db_path)
    try:
        update_trial(conn, ctx.trial_id, {"status": "running"})
    finally:
        conn.close()
    on_event("trial.status", {"trial_id": ctx.trial_id, "status": "running"})



def runner_budgets(ctx: _Context, config: Config) -> dict[str, int] | None:
    """``{vram_budget_mb, ram_budget_mb}`` for the trial's device (SPEC
    §5.7); None when either source is unavailable (defaults then drop)."""
    device_by_name = {d.get("device"): d
                      for d in ((ctx.build or {}).get("devices") or [])
                      if isinstance(d, dict)}
    entry = device_by_name.get(ctx.device)
    return placement_mod.resolve_budgets(config, entry, config.proc_root)



def constraint_violation(ctx: _Context, measurements: list[dict[str, Any]],
                         config: Config, db_path: Path) -> str | None:
    """First constraint violated by the measurements + flushed telemetry so
    far (M5 staged pruning); None when none is violated. Telemetry metrics
    use the samples flushed at this module boundary — none flushed yet means
    the metric is missing and its constraint is skipped (explicit-null
    semantics). Budgets resolve from the build's device table + MemTotal;
    unresolvable budgets drop the default constraints."""
    constraints = effective_constraints(
        ctx.experiment.get("constraints") or [],
        budgets=runner_budgets(ctx, config),
        margin_mb=config.placement_margin_mb,
        ram_free_floor_mb=config.ram_free_floor_mb,
    )
    if not constraints:
        return None
    metric_values: dict[str, float | None] = {
        c["metric"]: metric_value(measurements, c["metric"]) for c in constraints
    }
    conn = connect(db_path)
    try:
        samples = list_resource_samples(conn, ctx.trial_id, limit=RESOURCE_SAMPLE_CAP)
    finally:
        conn.close()
    for metric, value in telemetry_values(samples).items():
        if metric_values.get(metric) is None:
            metric_values[metric] = value
    violated = violated_constraints(metric_values, constraints)
    if not violated:
        return None
    first = violated[0]
    value = metric_values.get(first["metric"])
    measured = "n/a" if value is None else f"{value:g}"
    return (f"pruned by constraint {first['metric']} {first['comparator']} "
            f"{first['threshold']:g} (measured {measured})")



async def run_server_modules(ctx: _Context, port: int, sampler: TelemetrySampler,
                             on_event: EventCallback, log: _TrialLog,
                             config: Config, db_path: Path) -> ModuleOutcome:
    """SPEC §5.4 step 4: warm-up probe (discarded) + the selected server
    modules in canonical order (server latency -> concurrency; bench is
    already skipped per step 3). Telemetry phase is tagged per module stage.
    Module defects classify as ``other`` and never crash the pipeline
    (teardown always runs); rows produced before a failure are kept."""
    selected = [name for name in SERVER_MODULE_ORDER if name in ctx.modules]
    outcome = ModuleOutcome()
    # Legacy rows may carry names that predate the registry (S1
    # tolerate-with-note): record the skip, never complete silently.
    unknown = [name for name in ctx.modules if name not in MODULE_NAMES]
    for name in unknown:
        note = (f"module {name!r} is not a registered module; skipped "
                f"(registered: {', '.join(MODULE_NAMES)})")
        log.line(f"[server] {note}")
        on_event("trial.progress", {"trial_id": ctx.trial_id, "stage": "server",
                                    "module": name, "skipped": True,
                                    "reason": note})
    if not selected:
        return outcome
    async with httpx.AsyncClient(timeout=server_latency.REQUEST_TIMEOUT_S) as client:
        try:
            await server_latency.warmup(client, port)
        except httpx.HTTPError as exc:
            outcome.failure_reason = "other"
            outcome.failure_excerpt = f"warmup request failed: {exc}"
            return outcome
        for name in selected:
            sampler.phase = name
            log.line(f"[server] module {name}")
            on_event("trial.progress", {"trial_id": ctx.trial_id, "stage": "server",
                                        "module": name})
            try:
                result = await _SERVER_MODULES[name].run(client, port, ctx.config)
            except Exception as exc:
                result = ModuleOutcome(failure_reason="other",
                                       failure_excerpt=f"{name} module error: {exc!r}")
            for note in result.notes:
                log.line(f"[server:{name}] {note}")
                on_event("trial.progress", {"trial_id": ctx.trial_id, "stage": "server",
                                            "module": name, "skipped": True,
                                            "reason": note})
            outcome.measurements.extend(result.measurements)
            if result.failure_reason:
                outcome.failure_reason = result.failure_reason
                outcome.failure_excerpt = result.failure_excerpt
                break
            # M5 staged pruning (SPEC §7.4): after each module, check the
            # experiment's constraints against what is measured so far; a
            # violation stops the stage (the trial is stored ``pruned``).
            violation = constraint_violation(ctx, outcome.measurements, config, db_path)
            if violation:
                outcome.pruned = True
                outcome.prune_excerpt = violation
                break
    return outcome



async def server_stage(ctx: _Context, env: dict[str, str], sampler: TelemetrySampler,
                       on_event: EventCallback, log: _TrialLog, *,
                       config: Config, children: dict[int, asyncio.subprocess.Process],
                       gpu: Any, db_path: Path) -> _StageOutcome:
    build = ctx.build or {}
    if not build.get("server_path"):
        return _StageOutcome("failed", "other", "build has no server_path")
    port = _free_port()
    argv, _dropped = llamacpp.build_server_command(
        ctx.config, build, model_path=ctx.model_path,
        host="127.0.0.1", port=port,
    )
    command = llamacpp.shell_command(argv)
    ctx.command_lines.append(command)
    ctx.server_log_path = (Path(config.data_dir) / "artifacts"
                           / str(ctx.trial_id) / "server.log")
    log.line(f"[server] {command} (port {port})")
    on_event("trial.progress", {"trial_id": ctx.trial_id, "stage": "server",
                                "command": command, "port": port})
    server_writer = _CappedWriter(ctx.server_log_path, config.trial_log_cap_mb * MB)
    proc = await launch(ctx.trial_id, argv, env, children)
    sampler.pid = proc.pid
    sampler.phase = "server"
    update_status_running(ctx, on_event, db_path)
    digest = _StderrDigest(int(config.output_capture_cap_mb * MB))
    pumps = [
        asyncio.create_task(pump(proc.stdout, writers=[server_writer], log=log)),
        asyncio.create_task(pump(proc.stderr, writers=[server_writer],
                                       log=log, digest=digest)),
    ]

    healthy, health_reason = await wait_healthy(proc, port, config.server_start_timeout_s)
    exit_code: int | None = None
    needed_sigkill = False
    module_outcome: ModuleOutcome | None = None
    if healthy:
        # SPEC §5.4 step 4: run the selected server modules in order
        # (server latency -> concurrency) against the healthy server; bench
        # is already skipped (step 3). Teardown proceeds as in M2.
        module_outcome = await run_server_modules(ctx, port, sampler, on_event, log, config, db_path)
        exit_code, needed_sigkill = await terminate_group(proc, config.server_stop_grace_s)
    elif proc.returncode is not None:
        exit_code = proc.returncode
    else:
        exit_code, needed_sigkill = await terminate_group(proc, config.server_stop_grace_s)
    await asyncio.gather(*pumps)
    children.pop(ctx.trial_id, None)
    server_writer.close()
    log.flush()

    if not healthy:
        if health_reason == "timeout":
            reason = "server_start_timeout"
            excerpt = (f"server did not become healthy within "
                       f"{config.server_start_timeout_s}s")
        else:
            reason = classify_failure(exit_code if exit_code is not None else -1,
                                      digest.text) or "crash"
            excerpt = f"server exited early (code {exit_code})\n{digest.tail()}"
        return _StageOutcome("failed", reason, excerpt, exit_code, stage_key="server")
    if needed_sigkill:
        return _StageOutcome("failed", "hang_timeout",
                             "server ignored SIGTERM past the grace period; SIGKILLed",
                             exit_code, stage_key="server")
    # Baseline-return check (SPEC 5.4 step 4) -> needs_recovery.
    await baseline_check(ctx, on_event, gpu, db_path)
    if module_outcome is not None and module_outcome.failure_reason:
        return _StageOutcome("failed", module_outcome.failure_reason,
                             module_outcome.failure_excerpt, exit_code,
                             stage_key="server", measurements=module_outcome.measurements)
    if module_outcome is not None and module_outcome.pruned:
        # M5 staged pruning: a constraint was violated mid-stage; the trial
        # is stored ``pruned`` (no failure_reason), measurements kept.
        return _StageOutcome("pruned", None, module_outcome.prune_excerpt,
                             exit_code, stage_key="server",
                             measurements=module_outcome.measurements)
    measurements = module_outcome.measurements if module_outcome is not None else []
    return _StageOutcome("completed", exit_code=exit_code if exit_code is not None else 0,
                         stage_key="server", measurements=measurements)
