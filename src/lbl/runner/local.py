"""LocalRunner — the only Runner implementation (SPEC §5.1/§5.4, plan-m2 #6).

Pipeline under the GPU lock, stages strictly sequential: preflight -> env ->
bench (throughput-only trials) | server lifecycle (any server module, bench
skipped per SPEC 5.4 step 3) -> teardown -> persist. Telemetry samples
throughout at the configured rate; ram pressure abort kills the child group
fast and cleanly. Failure classification follows the SPEC §5.4 taxonomy with
excerpts from the capped stderr digest.

Server stage in M2 is lifecycle-only (launch, /health poll, OOM/early-exit
detection, SIGTERM->SIGKILL group, baseline-return check -> needs_recovery);
M3 adds the measurement modules. Cancellation and SIGTERM-ignoring hangs are
distinct: explicit cancel -> ``cancelled``; healthy-but-ignores-SIGTERM ->
SIGKILL after grace -> ``hang_timeout``.

Batching (SPEC 5.4 step 3): throughput-only trials of one experiment share
ONE bench invocation with comma lists for differing axes, attributed by row
config fields (never order). A failed or under-attributed batch discards
partial rows and retries each member individually; both attempts are recorded
in ``command_lines``. The shared batch log lives in the FIRST member's
artifacts dir (documented decision).
"""

from __future__ import annotations

import asyncio
import os
import platform
import threading
from pathlib import Path
from typing import Any, Callable

from .. import gate, llamacpp
from ..config import Config
from ..core import hostos
from ..db import connect
from ..db.repo import (
    artifacts_log_path,
    get_build,
    get_experiment,
    get_model,
    get_trial,
    insert_measurement,
    insert_resource_samples,
    update_trial,
)
from ..pins import BENCH_DEPTHS, N_GEN, N_PROMPT, REPETITIONS
from . import lifecycle
from . import preflight as preflight_mod
from .base import EventCallback, TrialResult, _Context, _StageOutcome, utcnow
from .failure import _StderrDigest, classify_failure
from .gpu_lock import GpuLock
from .telemetry import (
    ProcRamSource,
    TelemetrySampler,
    child_tree_memory,
    default_gpu_telemetry,
)
from .triallog import MB, _CappedWriter, _TrialLog

LOG_BATCH_INTERVAL_S = 0.5
SAMPLE_FLUSH_INTERVAL_S = 5.0


class LocalRunner:
    """Runs trials locally under the GPU lock. Injectables (telemetry sources,
    process scan, free-MiB source, child-memory walk) keep tests offline and
    hermetic (plan-m2 decisions); production uses the AMD sysfs or
    NVIDIA driver readings and /proc (or its Windows counterpart)."""

    def __init__(self, config: Config, db_path: str | Path, *,
                 gpu_lock: GpuLock | None = None, gpu_telemetry: Any = None,
                 ram_source: Any = None, process_scan: Callable[[], list[dict[str, Any]]] | None = None,
                 free_mb_source: Callable[[str], float | None] | None = None,
                 child_mem: Callable[[int], tuple[float, float] | None] | None = None):
        self.config = config
        self.db_path = Path(db_path)
        self.gpu_lock = gpu_lock or GpuLock(Path(config.data_dir) / "gpu.lock")
        self.gpu_telemetry = (gpu_telemetry if gpu_telemetry is not None
                              else default_gpu_telemetry(config.sysfs_root,
                                                         config.gpu_device_id))
        self.ram_source = ram_source if ram_source is not None else ProcRamSource(config.proc_root)
        self.process_scan = process_scan or (lambda: preflight_mod.scan_processes(config.proc_root))
        self.free_mb_source = free_mb_source
        self.child_mem = child_mem or (lambda pid: child_tree_memory(pid, config.proc_root))
        self._children: dict[int, asyncio.subprocess.Process] = {}
        self._cancel_requested: set[int] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    # ------------------------------------------------------------------ public

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def active_pids(self) -> set[int]:
        """Pids of live child processes (watchdog/preflight exclusion set)."""
        return {proc.pid for proc in self._children.values() if proc.returncode is None}

    async def run_trial(self, trial: dict[str, Any], on_event: EventCallback) -> TrialResult:
        trial_id = int(trial["id"])
        await self.gpu_lock.acquire({"trial_id": trial_id, "pid": os.getpid()})
        try:
            return await self._run_guarded(trial_id, on_event)
        finally:
            self.gpu_lock.release()

    def cancel(self, trial_id: int) -> None:
        """Stop a running trial's process group: SIGTERM now, SIGKILL after the
        grace period if it ignores SIGTERM. Safe from any thread; unknown or
        already-finished trials are no-ops (the queue marks queued ones)."""
        self._cancel_requested.add(trial_id)
        proc = self._children.get(trial_id)
        if proc is None:
            return
        threading.Thread(target=lifecycle.escalate_kill,
                           args=(proc, self.config.server_stop_grace_s), daemon=True).start()

    # ------------------------------------------------------------------ internals

    async def _run_guarded(self, trial_id: int, on_event: EventCallback) -> TrialResult:
        conn = connect(self.db_path)
        try:
            row = get_trial(conn, trial_id)
            if row is None:
                return TrialResult(trial_id=trial_id, status="failed",
                                   failure_reason="other", failure_excerpt="trial not found")
            ctx = self._load_context(conn, row)
            if ctx is None:
                return self._fail(conn, trial_id, on_event, "other",
                                  "trial context incomplete (experiment/build/model)", None)
            return await self._pipeline(ctx, on_event)
        finally:
            conn.close()

    def _load_context(self, conn, row: dict[str, Any]) -> _Context | None:
        experiment = get_experiment(conn, row["experiment_id"])
        if experiment is None:
            return None
        build = get_build(conn, experiment["build_id"]) if experiment.get("build_id") else None
        model = get_model(conn, row["model_id"]) if row.get("model_id") else None
        config = dict(row.get("config") or {})
        modules = list(config.get("modules") or experiment.get("modules") or ["throughput"])
        device = gate.resolve_device(config, experiment.get("devices"),
                                     self.config.default_devices,
                                     (build or {}).get("devices") or [])
        return _Context(
            trial_id=int(row["id"]), row=row, experiment=experiment, build=build,
            model=model, config=config, modules=modules, device=device,
            model_path=llamacpp.main_model_path(model),
        )

    def _update(self, conn, ctx: _Context, fields: dict[str, Any]) -> None:
        update_trial(conn, ctx.trial_id, fields)

    def _stage(self, conn, ctx: _Context, on_event: EventCallback, name: str) -> None:
        self._update(conn, ctx, {"stage_reached": name})
        on_event("trial.progress", {"trial_id": ctx.trial_id, "stage": name})

    def _fail(self, conn, trial_id: int, on_event: EventCallback, reason: str,
              excerpt: str, stage: str | None,
              extra_fields: dict[str, Any] | None = None) -> TrialResult:
        fields: dict[str, Any] = {
            "status": "failed", "failure_reason": reason,
            "failure_excerpt": excerpt[:4000] if excerpt else None,
            "finished_at": utcnow(),
        }
        if stage:
            fields["stage_reached"] = stage
        if extra_fields:
            fields.update(extra_fields)
        update_trial(conn, trial_id, fields)
        on_event("trial.status", {"trial_id": trial_id, "status": "failed",
                                  "failure_reason": reason})
        return TrialResult(trial_id=trial_id, status="failed", failure_reason=reason,
                           failure_excerpt=fields["failure_excerpt"], stage_reached=stage)

    async def _pipeline(self, ctx: _Context, on_event: EventCallback) -> TrialResult:
        conn = connect(self.db_path)
        try:
            self._update(conn, ctx, {"status": "starting", "started_at": utcnow()})
            on_event("trial.status", {"trial_id": ctx.trial_id, "status": "starting"})

            # ---- preflight (SPEC 5.4 step 1)
            self._stage(conn, ctx, on_event, "preflight")
            free_source = self.free_mb_source or (
                lambda device: preflight_mod.default_free_mb_source(ctx.build or {}, device)
            )
            try:
                baselines = preflight_mod.preflight(
                    proc_root=self.config.proc_root, gpu=self.gpu_telemetry,
                    ram=self.ram_source, free_mb_source=free_source,
                    device=ctx.device, own_pids=self.active_pids,
                )
            except preflight_mod.PreconditionFailed as exc:
                return self._fail(conn, ctx.trial_id, on_event, "precondition_failed",
                                  str(exc), "preflight")
            self._update(conn, ctx, baselines)
            ctx.row.update(baselines)  # baseline-return check compares against these

            # ---- env capture (SPEC 5.4 step 2: allowlist only)
            self._stage(conn, ctx, on_event, "env")
            if ctx.build is None:
                return self._fail(conn, ctx.trial_id, on_event, "other",
                                  "experiment has no build", "env")
            snapshot = llamacpp.capture_env(
                lib_dir=ctx.build["lib_dir"],
                chat_template_file=ctx.config.get("chat_template_file"),
            )
            snapshot["build_commit"] = ctx.build.get("git_commit")
            snapshot["kernel"] = platform.release()
            self._update(conn, ctx, {"env_snapshot": snapshot})
            env = llamacpp.exec_env(lib_dir=ctx.build["lib_dir"])

            # ---- telemetry throughout (SPEC 5.4 step 6)
            sampler = TelemetrySampler(
                gpu=self.gpu_telemetry, ram=self.ram_source,
                interval_hz=self.config.telemetry_interval_hz,
                floor_mb=self.config.ram_free_floor_mb,
                swap_delta_mb=self.config.ram_swap_delta_mb,
                child_mem=self.child_mem,
            )
            sampler.note_baseline()
            samples: list[dict[str, Any]] = []
            aborts: list[str] = []
            stop_telemetry = asyncio.Event()

            def on_sample(sample: dict[str, Any]) -> None:
                samples.append(sample)
                on_event("telemetry", {"trial_id": ctx.trial_id, **sample})

            def on_abort(reason: str) -> None:
                aborts.append(reason)
                # The sampler can fire its first sample before the stage's
                # launch registers the child: resolve-then-kill, not now-kill.
                threading.Thread(target=lifecycle.abort_kill,
                                 args=(self._children, ctx.trial_id,
                                       self.config.server_stop_grace_s), daemon=True).start()

            async def flush_samples() -> None:
                if not samples:
                    return
                batch = list(samples)
                samples.clear()
                flush_conn = connect(self.db_path)
                try:
                    insert_resource_samples(
                        flush_conn, [{**s, "trial_id": ctx.trial_id} for s in batch])
                finally:
                    flush_conn.close()

            sampler_task = asyncio.create_task(
                sampler.run(on_sample, on_abort, stop_telemetry))
            flush_task = asyncio.create_task(
                self._sample_flush_loop(flush_samples, stop_telemetry))

            log = _TrialLog(
                artifacts_log_path(self.config.data_dir, ctx.trial_id),
                self.config.trial_log_cap_mb * MB,
                lambda lines: on_event("trial.log", {"trial_id": ctx.trial_id, "lines": lines}),
            )
            batcher_stop = asyncio.Event()
            batcher_task = asyncio.create_task(self._log_batch_loop(log, batcher_stop))

            outcome: _StageOutcome
            try:
                server_modules = [m for m in ctx.modules if m != "throughput"]
                if server_modules:
                    # SPEC 5.4 step 3: server modules selected -> skip bench.
                    self._stage(conn, ctx, on_event, "server")
                    outcome = await lifecycle.server_stage(
                    ctx, env, sampler, on_event, log,
                    config=self.config, children=self._children,
                    gpu=self.gpu_telemetry, db_path=self.db_path)
                else:
                    self._stage(conn, ctx, on_event, "bench")
                    outcome = await self._bench_stage(ctx, env, sampler, on_event, log)
            finally:
                # ---- teardown (SPEC 5.4 step 4 group handling + step 7 persist)
                self._stage(conn, ctx, on_event, "teardown")
                stop_telemetry.set()
                batcher_stop.set()
                await asyncio.gather(sampler_task, flush_task, batcher_task,
                                     return_exceptions=True)
                await flush_samples()
                log.close()
                await lifecycle.ensure_group_dead(self._children, ctx.trial_id)

            return self._finalize(conn, ctx, on_event, outcome, aborts)
        finally:
            conn.close()

    async def _sample_flush_loop(self, do_flush: Callable[[], Any],
                                 stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=SAMPLE_FLUSH_INTERVAL_S)
            except asyncio.TimeoutError:
                await do_flush()

    async def _log_batch_loop(self, log: _TrialLog, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=LOG_BATCH_INTERVAL_S)
            except asyncio.TimeoutError:
                log.flush()

    def _finalize(self, conn, ctx: _Context, on_event: EventCallback,
                  outcome: _StageOutcome, aborts: list[str]) -> TrialResult:
        """Cancel/abort precedence over the stage outcome, then persist."""
        status, reason, excerpt = outcome.status, outcome.failure_reason, outcome.failure_excerpt
        if ctx.trial_id in self._cancel_requested:
            self._cancel_requested.discard(ctx.trial_id)
            status, reason, excerpt = "cancelled", "cancelled", None
        elif aborts:
            # The ram-pressure abort is the root cause; the stage's exit-code
            # excerpt (the kill's effect) is appended, not preferred.
            status, reason = "failed", "ram_pressure_abort"
            excerpt = f"{aborts[0]}\n{excerpt}" if excerpt else aborts[0]
        fields: dict[str, Any] = {
            "status": status,
            "failure_reason": reason,
            "failure_excerpt": (excerpt[:4000] if excerpt else None),
            "finished_at": utcnow(),
            "command_lines": ctx.command_lines,
            "stage_reached": "persist",
        }
        if ctx.server_log_path is not None:
            fields["server_log_path"] = str(ctx.server_log_path)
        if outcome.exit_code is not None and outcome.stage_key:
            fields["exit_codes"] = {outcome.stage_key: outcome.exit_code}
        self._update(conn, ctx, fields)
        for measurement in outcome.measurements:
            insert_measurement(conn, {**measurement, "trial_id": ctx.trial_id})
        final_status = status
        on_event("trial.status", {"trial_id": ctx.trial_id, "status": final_status,
                                  "failure_reason": reason})
        return TrialResult(trial_id=ctx.trial_id, status=final_status,
                           failure_reason=reason, failure_excerpt=fields["failure_excerpt"],
                           stage_reached="persist", command_lines=ctx.command_lines,
                           exit_codes=fields.get("exit_codes") or {},
                           measurements=outcome.measurements)

    # ------------------------------------------------------------------ bench

    async def _bench_stage(self, ctx: _Context, env: dict[str, str], sampler: TelemetrySampler,
                           on_event: EventCallback, log: _TrialLog) -> _StageOutcome:
        build = ctx.build or {}
        if not build.get("bench_path"):
            return _StageOutcome("failed", "other", "build has no bench_path")
        config = ctx.config
        argv, _dropped = llamacpp.build_bench_command(
            config, build, model_path=ctx.model_path,
            depths=config.get("depths") or BENCH_DEPTHS,
            n_prompt=config.get("n_prompt") or N_PROMPT,
            n_gen=config.get("n_gen") or N_GEN,
            repetitions=config.get("repetitions") or REPETITIONS,
        )
        command = llamacpp.shell_command(argv)
        ctx.command_lines.append(command)
        log.line(f"[bench] {command}")
        on_event("trial.progress", {"trial_id": ctx.trial_id, "stage": "bench",
                                    "command": command})
        proc = await lifecycle.launch(ctx.trial_id, argv, env, self._children)
        sampler.pid = proc.pid
        sampler.phase = "bench"
        lifecycle.update_status_running(ctx, on_event, self.db_path)
        rows: list[dict[str, Any]] = []
        digest = _StderrDigest(int(self.config.output_capture_cap_mb * MB))
        pumps = [
            asyncio.create_task(lifecycle.pump(proc.stdout, log=log, rows=rows)),
            asyncio.create_task(lifecycle.pump(proc.stderr, log=log, digest=digest)),
        ]
        exit_code = await proc.wait()
        await asyncio.gather(*pumps)
        self._children.pop(ctx.trial_id, None)
        log.flush()
        if exit_code != 0:
            reason = classify_failure(exit_code, digest.text) or "crash"
            return _StageOutcome("failed", reason,
                                 f"llama-bench exited {exit_code}\n{digest.tail()}",
                                 exit_code, stage_key="bench")
        measurements = llamacpp.rows_to_measurements(rows)
        return _StageOutcome("completed", exit_code=exit_code, measurements=measurements,
                             stage_key="bench")

    # ------------------------------------------------------------------ batching

    async def run_batch(self, trials: list[dict[str, Any]],
                        on_event: EventCallback) -> list[TrialResult]:
        """One bench invocation for a homogeneous group (same experiment, model,
        device, throughput-only). Falls back to individual runs when the group
        is not batchable or the batch fails/under-attributes (SPEC 5.4 step 3)."""
        if len(trials) < 2 or not self._batchable(trials):
            return [await self.run_trial(trial, on_event) for trial in trials]
        conn = connect(self.db_path)
        try:
            contexts = []
            for trial in trials:
                row = get_trial(conn, trial["id"])
                if row is None:
                    continue
                ctx = self._load_context(conn, row)
                if ctx is None:
                    return [await self.run_trial(trial, on_event) for trial in trials]
                contexts.append(ctx)
            batch_config = batch_config_for([ctx.config for ctx in contexts])
            build = contexts[0].build or {}
            if len(contexts) < 2 or batch_config is None or not build.get("bench_path"):
                return [await self.run_trial(trial, on_event) for trial in trials]
        finally:
            conn.close()

        first = contexts[0]
        await self.gpu_lock.acquire({"trial_id": first.trial_id, "pid": os.getpid(),
                                     "batch": len(contexts)})
        try:
            return await self._run_batch(contexts, on_event, batch_config)
        finally:
            self.gpu_lock.release()

    def _batchable(self, trials: list[dict[str, Any]]) -> bool:
        experiment_ids = {int(t["experiment_id"]) for t in trials}
        model_ids = {t.get("model_id") for t in trials}
        devices = {(t.get("config") or {}).get("device") for t in trials}
        modules = {tuple((t.get("config") or {}).get("modules")
                         or ("throughput",)) for t in trials}
        return (len(experiment_ids) == 1 and len(model_ids) == 1
                and len(devices) == 1
                and all(m == ("throughput",) for m in modules))

    def _stage_all(self, conn, contexts: list[_Context], on_event: EventCallback,
                   name: str) -> None:
        for ctx in contexts:
            self._update(conn, ctx, {"stage_reached": name})
        on_event("trial.progress", {"trial_id": contexts[0].trial_id, "stage": name})

    def _member_result(self, conn, ctx: _Context, on_event: EventCallback, status: str,
                       reason: str, excerpt: str | None,
                       exit_codes: dict[str, int]) -> TrialResult:
        self._update(conn, ctx, {"status": status, "failure_reason": reason,
                                 "failure_excerpt": excerpt, "finished_at": utcnow(),
                                 "command_lines": ctx.command_lines,
                                 "exit_codes": exit_codes, "stage_reached": "persist"})
        on_event("trial.status", {"trial_id": ctx.trial_id, "status": status,
                                  "failure_reason": reason})
        return TrialResult(trial_id=ctx.trial_id, status=status, failure_reason=reason,
                           failure_excerpt=excerpt, command_lines=ctx.command_lines,
                           exit_codes=exit_codes)

    async def _run_batch(self, contexts: list[_Context], on_event: EventCallback,
                         batch_config: dict[str, Any]) -> list[TrialResult]:
        """The batch itself. Preflight/env are shared (one GPU hold, one device);
        telemetry samples land in every member's resource_samples; a failed or
        under-attributed batch retries members individually WITHOUT re-acquiring
        the lock this batch already holds."""
        conn = connect(self.db_path)
        try:
            first = contexts[0]
            build = first.build or {}
            for ctx in contexts:
                self._update(conn, ctx, {"status": "starting"})

            self._stage_all(conn, contexts, on_event, "preflight")
            free_source = self.free_mb_source or (
                lambda device: preflight_mod.default_free_mb_source(build, device))
            try:
                baselines = preflight_mod.preflight(
                    proc_root=self.config.proc_root, gpu=self.gpu_telemetry,
                    ram=self.ram_source, free_mb_source=free_source,
                    device=first.device, own_pids=self.active_pids)
            except preflight_mod.PreconditionFailed as exc:
                return [self._fail(conn, ctx.trial_id, on_event, "precondition_failed",
                                   str(exc), "preflight") for ctx in contexts]
            for ctx in contexts:
                self._update(conn, ctx, baselines)

            self._stage_all(conn, contexts, on_event, "env")
            snapshot = llamacpp.capture_env(
                lib_dir=build["lib_dir"],
                chat_template_file=first.config.get("chat_template_file"))
            snapshot["build_commit"] = build.get("git_commit")
            snapshot["kernel"] = platform.release()
            for ctx in contexts:
                self._update(conn, ctx, {"env_snapshot": snapshot})
            env = llamacpp.exec_env(lib_dir=build["lib_dir"])

            argv, _dropped = llamacpp.build_bench_command(
                batch_config, build, model_path=first.model_path,
                depths=batch_config.get("depths") or BENCH_DEPTHS,
                n_prompt=batch_config.get("n_prompt") or N_PROMPT,
                n_gen=batch_config.get("n_gen") or N_GEN,
                repetitions=batch_config.get("repetitions") or REPETITIONS)
            command = llamacpp.shell_command(argv)
            for ctx in contexts:
                ctx.command_lines.append(command)  # one batch line per member (SPEC 5.4)
            self._stage_all(conn, contexts, on_event, "bench")
            on_event("trial.progress", {"trial_id": first.trial_id, "stage": "bench",
                                        "command": command, "batch": len(contexts)})
            log = _TrialLog(artifacts_log_path(self.config.data_dir, first.trial_id),
                            self.config.trial_log_cap_mb * MB,
                            lambda lines: on_event("trial.log",
                                                  {"trial_id": first.trial_id, "lines": lines}))
            log.line(f"[bench batch x{len(contexts)}] {command}")
            writer = _CappedWriter(log.writer.path.parent / "bench.log",
                                   self.config.trial_log_cap_mb * MB)

            proc = await asyncio.create_subprocess_exec(
                *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL, env=env,
                **hostos.new_group_kwargs())
            for ctx in contexts:
                self._children[ctx.trial_id] = proc
                self._update(conn, ctx, {"status": "running", "started_at": utcnow()})
            on_event("trial.status", {"trial_id": first.trial_id, "status": "running"})

            rows: list[dict[str, Any]] = []
            digest = _StderrDigest(int(self.config.output_capture_cap_mb * MB))
            pumps = [
                asyncio.create_task(lifecycle.pump(proc.stdout, writers=[writer],
                                              log=log, rows=rows)),
                asyncio.create_task(lifecycle.pump(proc.stderr, writers=[writer],
                                              log=log, digest=digest)),
            ]

            samples: list[dict[str, Any]] = []
            aborts: list[str] = []
            stop_telemetry = asyncio.Event()
            sampler = TelemetrySampler(
                gpu=self.gpu_telemetry, ram=self.ram_source,
                interval_hz=self.config.telemetry_interval_hz,
                floor_mb=self.config.ram_free_floor_mb,
                swap_delta_mb=self.config.ram_swap_delta_mb,
                child_mem=self.child_mem)
            sampler.note_baseline()
            sampler.phase = "bench"

            def on_sample(sample: dict[str, Any]) -> None:
                samples.append(sample)
                for ctx in contexts:
                    on_event("telemetry", {"trial_id": ctx.trial_id, **sample})

            def on_abort(reason: str) -> None:
                aborts.append(reason)
                threading.Thread(target=lifecycle.escalate_kill,
                                   args=(proc, self.config.server_stop_grace_s), daemon=True).start()

            async def flush_samples() -> None:
                if not samples:
                    return
                batch = list(samples)
                samples.clear()
                flush_conn = connect(self.db_path)
                try:
                    for ctx in contexts:
                        insert_resource_samples(
                            flush_conn, [{**s, "trial_id": ctx.trial_id} for s in batch])
                finally:
                    flush_conn.close()

            sampler_task = asyncio.create_task(sampler.run(on_sample, on_abort, stop_telemetry))

            exit_code = await proc.wait()
            await asyncio.gather(*pumps)
            stop_telemetry.set()
            await sampler_task
            for ctx in contexts:
                self._children.pop(ctx.trial_id, None)
            writer.close()
            log.close()
            await flush_samples()

            cancelled = [ctx.trial_id for ctx in contexts
                         if ctx.trial_id in self._cancel_requested]
            for trial_id in cancelled:
                self._cancel_requested.discard(trial_id)
            if cancelled:
                return [self._member_result(conn, ctx, on_event, "cancelled", "cancelled",
                                            None, {"bench": exit_code}) for ctx in contexts]
            if aborts:
                return [self._member_result(conn, ctx, on_event, "failed",
                                            "ram_pressure_abort", aborts[0],
                                            {"bench": exit_code}) for ctx in contexts]

            attributed = attribute_rows(rows, contexts) if exit_code == 0 else {}
            if exit_code != 0 or any(not attributed.get(ctx.trial_id) for ctx in contexts):
                # Ambiguous batch (SPEC 5.4 step 3): discard partial rows, retry
                # each member individually; BOTH attempts stay recorded in
                # command_lines (the batch line plus each member's own line).
                results = []
                for ctx in contexts:
                    result = await self._run_guarded(ctx.trial_id, on_event)
                    result.command_lines = ctx.command_lines + result.command_lines
                    update_trial(conn, ctx.trial_id, {"command_lines": result.command_lines})
                    results.append(result)
                return results

            results = []
            for ctx in contexts:
                measurements = llamacpp.rows_to_measurements(
                    attributed[ctx.trial_id], tags={"trial_id": ctx.trial_id})
                for measurement in measurements:
                    insert_measurement(conn, {**measurement, "trial_id": ctx.trial_id})
                self._update(conn, ctx, {
                    "status": "completed", "stage_reached": "persist",
                    "finished_at": utcnow(), "command_lines": ctx.command_lines,
                    "exit_codes": {"bench": exit_code},
                })
                on_event("trial.status", {"trial_id": ctx.trial_id, "status": "completed"})
                results.append(TrialResult(trial_id=ctx.trial_id, status="completed",
                                           exit_codes={"bench": exit_code},
                                           command_lines=ctx.command_lines,
                                           measurements=measurements))
            return results
        finally:
            conn.close()


def batch_config_for(configs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Union config for one batched invocation; None when the members cannot
    batch. Batchable: every canonical key set by EVERY member (a key set by
    only some members would change semantics for the others). Keys with several
    distinct values become comma lists (SPEC 5.4 step 3); list-valued keys with
    differing values and differing ``extra_args`` refuse the batch."""
    if not configs:
        return None
    keys: set[str] = set()
    for config in configs:
        for key, value in config.items():
            if (value is None or key in llamacpp.NON_FLAG_KEYS
                    or key in llamacpp.RUNNER_OWNED or key not in llamacpp.ACCEPTS):
                continue
            keys.add(key)
    batch: dict[str, Any] = {}
    for key in sorted(keys):
        values = [config.get(key) for config in configs]
        if any(value is None for value in values):
            return None
        if key == "extra_args":
            if len({tuple(value) for value in values}) > 1:
                return None
            batch[key] = values[0]
            continue
        distinct: list[Any] = []
        for value in values:
            if llamacpp.normalize_value(value) not in [llamacpp.normalize_value(v) for v in distinct]:
                distinct.append(value)
        if len(distinct) > 1:
            if isinstance(values[0], (list, tuple)):
                return None  # list-valued axis with differing values: refuse
            batch[key] = distinct
        else:
            batch[key] = values[0]
    return batch


def attribute_rows(rows: list[dict[str, Any]],
                   contexts: list[_Context]) -> dict[int, list[dict[str, Any]]]:
    """Split batch rows back to trials by config fields, not order (SPEC 5.4
    step 3). A row is claimed by the first trial it matches; pp and tg rows of
    one trial both match its config and are both kept."""
    out: dict[int, list[dict[str, Any]]] = {ctx.trial_id: [] for ctx in contexts}
    claimed: set[int] = set()
    for ctx in contexts:
        for index, row in enumerate(rows):
            if index in claimed:
                continue
            if llamacpp.row_matches_config(row, ctx.config):
                claimed.add(index)
                out[ctx.trial_id].append(row)
    return out