"""In-process queue (SPEC §5.4, §9.1, plan-m2 #7): one asyncio worker that
dequeues trials one at a time under the runner's GPU lock, batches
throughput-only groups into single bench invocations, and owns pause/resume/
cancel/halt plus the mid-run precondition watchdog.

Queue-time gating: M2 checks stay FIRST with their exact pinned excerpts —
capability presence, device existence + iGPU exclusion (conditional on the
experiment ``allow_igpu`` flag) fail ``unsupported_config`` trial rows BEFORE
queueing (zero subprocesses); ``extra_shards`` readability fails ``other`` rows.
M4 adds the versioned validity registry (:mod:`lbl.validity`) after them, the
placement estimate persisted on every trial row (queued and rejected; migration
004), config_hash dedupe against completed trials (``skipped`` result key), and
resume/rerun semantics (plan-m4 decisions).

Halting: a precondition break mid-run (foreign llama-swap/llama-server appears)
or a ``needs_recovery`` flag halts the queue with a ``system.alert`` and pauses
active experiments — foreign processes are never killed, and the current trial
completes (pause semantics). Resume clears the halt.

M5 (plan-m5): Bayesian ask-tell experiments. A running bayesian experiment gets
one study-asked trial per worker pass (:meth:`QueueService._ask_bayesian`);
terminal trials are told to their study in ``data/optuna.db``; ``max_failures_fraction``
of failed trials pauses the experiment once with a ``system.alert`` (kind
``max_failures``), sticky until an explicit resume. A config that raises at the
ask gate pauses that experiment with the error recorded on it
(``experiments.error``, migration 006) and a ``system.alert`` (kind
``ask_error``); the pause is sticky until resume/start, so one malformed
experiment never kills the worker task and never churns.

Simple search (plan-simple-mode phase 5): a running ``simple`` experiment gets
one trial per worker pass from ``optimizer.simple_search``, replayed from its
stored trials (:meth:`QueueService._ask_simple`). Identical settings run again
on purpose (no config_hash dedupe), rows are never re-queued, and the verdict
is stored as ``strategy.verdict``.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .. import gate
from ..benchmarks import metric_value, telemetry_values
from ..config import Config
from ..db import connect
from ..db.repo import (
    RESOURCE_SAMPLE_CAP,
    cancel_experiment_trials,
    completed_by_hash,
    count_active_trials,
    get_build,
    get_experiment,
    get_model,
    get_setting,
    get_trial,
    insert_trial,
    list_experiments,
    list_measurements,
    list_resource_samples,
    list_trials,
    update_experiment,
    update_trial,
)
from ..optimizer.bayesian import BayesianManager
from ..optimizer.simple_search import (
    ModelShape,
    Trial,
    Verdict,
    max_trials,
    next_step,
    over_limit,
)
from ..placement import estimate_placement
from ..taxonomy import RETRYABLE_FAILURE_REASONS, TERMINAL_FAIL_STATUSES
from . import preflight as preflight_mod
from .base import Runner, TrialResult, utcnow

POLL_INTERVAL_S = 0.5
WATCHDOG_INTERVAL_S = 2.0
STOP_WAIT_S = 30.0

logger = logging.getLogger(__name__)


class QueueService:
    """One worker, one GPU (the runner holds the lock per trial/batch)."""

    def __init__(self, config: Config, db_path: str | Path, runner: Runner,
                 events: Any = None):
        self.config = config
        self.db_path = Path(db_path)
        self.runner = runner
        self.events = events
        self.paused = False
        self.halted = False
        self._current: int | None = None
        self._task: asyncio.Task | None = None
        self._watchdog_task: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._wakeup = asyncio.Event()
        # Bayesian max-failures pauses (M5, plan-m5): per experiment, sticky
        # until an explicit resume; _sync_experiment never un-pauses these.
        self._mf_paused: set[int] = set()

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        """Spawn the worker + watchdog on the running loop (FastAPI lifespan)."""
        self.runner.bind_loop(asyncio.get_running_loop())
        self._task = asyncio.create_task(self._worker())
        self._watchdog_task = asyncio.create_task(self._watchdog_loop())

    async def stop(self) -> None:
        """Graceful shutdown: cancel the current trial (no orphans), then let
        the worker drain."""
        if self._current is not None:
            conn = connect(self.db_path)
            try:  # a shutdown is not a failed trial: the search asks for it again
                current = get_trial(conn, self._current)
                if current:
                    self._drop_from_search(conn, int(current["experiment_id"]),
                                           [self._current])
            finally:
                conn.close()
            self.runner.cancel(self._current)
        self._stop.set()
        self._wakeup.set()
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=STOP_WAIT_S)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()

    def notify(self) -> None:
        self._wakeup.set()

    # ------------------------------------------------------------------ emitting

    def _emit(self, event_type: str, data: dict[str, Any]) -> None:
        if self.events is not None:
            self.events.emit(event_type, data)

    # ------------------------------------------------------------------ enqueue

    def enqueue_experiment_configs(self, experiment_id: int,
                                   configs: list[dict[str, Any]]) -> dict[str, Any]:
        """Queue-time gating + validation (M2 checks first, then the M4
        validity registry). Returns ``{"queued": [trial_ids], "rejected":
        [{trial_id, failure_reason, excerpt}], "skipped": [trial_ids]}``;
        rejected rows are persisted failed trials that never enter the queue
        (zero subprocesses). Completed configs are skipped by config_hash;
        every row (queued or rejected) carries the placement estimate."""
        conn = connect(self.db_path)
        try:
            experiment = get_experiment(conn, experiment_id)
            if experiment is None:
                raise KeyError(f"experiment {experiment_id} not found")
            build = (get_build(conn, experiment["build_id"])
                     if experiment.get("build_id") else None)
            if build is None:
                raise ValueError("experiment has no build; set build_id before starting")
            model = (get_model(conn, experiment["model_ids"][0])
                     if experiment.get("model_ids") else None)
            modules = experiment.get("modules") or ["throughput"]
            bundle = gate.build_bundle(
                self.config, build=build, build_id=experiment["build_id"],
                model=model, modules=modules,
                devices=list(experiment.get("devices") or []),
                allow_igpu=bool(experiment.get("allow_igpu")),
                strategy=experiment.get("strategy") or {},
            )
            # Experiment-level bench token defaults (007): fill in configs that
            # do not carry them; an explicit config value wins.
            token_defaults = {key: experiment.get(key)
                              for key in ("n_prompt", "n_gen")
                              if experiment.get(key) is not None}
            completed_hashes = completed_by_hash(conn, experiment_id)
            queued: list[int] = []
            rejected: list[dict[str, Any]] = []
            skipped: list[int] = []
            for config in configs:
                config = dict(config)
                for key, value in token_defaults.items():
                    config.setdefault(key, value)
                result = gate.gate_config(config, bundle)
                if result.config_hash in completed_hashes:
                    skipped.append(completed_hashes[result.config_hash])
                    continue
                if result.violations:
                    first = result.violations[0]
                    rejected.append(self._reject(conn, experiment_id, config,
                                                first["failure_reason"],
                                                first["excerpt"],
                                                placement=result.placement))
                    continue
                queued.append(insert_trial(conn, {
                    "experiment_id": experiment_id,
                    "model_id": model["id"] if model else None,
                    "config": {**config, "device": result.device, "modules": modules},
                    "config_hash": result.config_hash,
                    "placement": result.placement,
                }))
            if queued and not self.halted:
                fields: dict[str, Any] = {"status": "running"}
                if not experiment.get("started_at"):
                    fields["started_at"] = utcnow()
                self._set_status(conn, experiment_id, "running", fields)
            self.notify()
            return {"queued": queued, "rejected": rejected, "skipped": skipped}
        finally:
            conn.close()

    def _reject(self, conn, experiment_id: int, config: dict[str, Any],
                reason: str, excerpt: str,
                placement: dict[str, Any] | None = None) -> dict[str, Any]:
        trial_id = insert_trial(conn, {
            "experiment_id": experiment_id,
            "config": config,
            "status": "failed",
            "failure_reason": reason,
            "failure_excerpt": excerpt,
            "finished_at": utcnow(),
            "placement": placement,
        })
        return {"trial_id": trial_id, "failure_reason": reason, "excerpt": excerpt}

    # ------------------------------------------------------------------ bayesian (M5)

    def enqueue_bayesian(self, experiment_id: int) -> dict[str, Any]:
        """Start a Bayesian experiment (SPEC §7.2-7.3, plan-m5): no upfront
        configs — the worker asks the study for one trial per pass while the
        experiment runs and budget remains. Start preconditions are validated
        here (build/space/objectives/count); validity gating happens per ask."""
        conn = connect(self.db_path)
        try:
            experiment = get_experiment(conn, experiment_id)
            if experiment is None:
                raise KeyError(f"experiment {experiment_id} not found")
            strategy = experiment.get("strategy") or {}
            if strategy.get("type") != "bayesian":
                raise ValueError(f"experiment {experiment_id} strategy is not bayesian")
            if not experiment.get("build_id"):
                raise ValueError("experiment has no build; set build_id before starting")
            if not experiment.get("space"):
                raise ValueError("bayesian experiment needs a non-empty parameter space")
            if not experiment.get("objectives"):
                raise ValueError("bayesian experiment needs at least one objective")
            count = int(strategy.get("count") or 0)
            if count <= 0:
                raise ValueError("bayesian strategy needs count > 0")
            self._mf_paused.discard(experiment_id)
            fields: dict[str, Any] = {"status": "running", "error": None}
            if not experiment.get("started_at"):
                fields["started_at"] = utcnow()
            self._set_status(conn, experiment_id, "running", fields)
            self.notify()
            return {"experiment_id": experiment_id, "status": "running",
                    "mode": "bayesian", "budget": count}
        finally:
            conn.close()

    def _ask_bayesian(self) -> None:
        """One ask per worker pass per running Bayesian experiment (SPEC §7.3):
        the study proposes the next config (validity-gated by rejection
        re-sampling, deduped against completed configs); a valid ask inserts one
        queued trial. Paused/mf-paused experiments, exhausted budgets and
        in-flight trials are skipped; rejected asks create no trial row. A
        malformed config that raises at the ask gate pauses that experiment
        with the error recorded on it (settings stay intact for editing)."""
        conn = connect(self.db_path)
        try:
            experiments = list_experiments(conn)
        finally:
            conn.close()
        for exp in experiments:
            if exp["status"] != "running":
                continue
            if (exp.get("strategy") or {}).get("type") != "bayesian":
                continue
            experiment_id = int(exp["id"])
            if experiment_id in self._mf_paused:
                continue
            conn = connect(self.db_path)
            try:
                if count_active_trials(conn, experiment_id):
                    continue  # one trial in flight per experiment
                build = (get_build(conn, exp["build_id"])
                         if exp.get("build_id") else None)
                if build is None:
                    continue  # enqueue_bayesian validated this; defensive
                model = (get_model(conn, exp["model_ids"][0])
                         if exp.get("model_ids") else None)
                manager = BayesianManager(exp, app_config=self.config,
                                          db_path=self.db_path, build=build,
                                          model=model)
                if manager.told_count >= manager.budget:
                    continue  # budget exhausted
                result = manager.ask_next()
                if (result is None and manager.rejected_asks
                        and not list_trials(conn, experiment_id=experiment_id)):
                    # Every ask was validity-rejected and no trial row exists:
                    # the budget would burn silently to a zero-trial "completed".
                    # Record the reason and pause instead, like any other ask
                    # failure (sticky until resume/start; settings stay intact).
                    excerpt = manager.last_violations[0]["excerpt"]
                    self._pause_on_ask_error(conn, experiment_id, (
                        f"experiment {experiment_id}: all {manager.rejected_asks} asks "
                        f"rejected at the validity gate — no config queued "
                        f"(last: {excerpt})"))
            except Exception as exc:
                # The queue holds the worker task reference, so an uncaught
                # exception here would kill the queue silently (asyncio never
                # logs it). Record the error on the experiment (settings stay
                # intact for the user to edit), pause it, and alert; the error
                # makes the pause sticky in _sync_experiment until resume.
                logger.exception("bayesian ask failed for experiment %d", experiment_id)
                self._pause_on_ask_error(conn, experiment_id, (
                    f"experiment {experiment_id}: ask failed "
                    f"({type(exc).__name__}: {exc})"))
            finally:
                conn.close()

    def _pause_on_ask_error(self, conn, experiment_id: int, message: str) -> None:
        self._set_status(conn, experiment_id, "paused", {"error": message})
        self._emit("system.alert", {"kind": "ask_error", "experiment_id": experiment_id,
                                    "message": message})

    # ------------------------------------------------------------------ simple search

    def enqueue_simple(self, experiment_id: int) -> dict[str, Any]:
        """Start (or continue) a ``simple`` experiment, as created by
        ``services.experiments.create_simple_experiment``."""
        conn = connect(self.db_path)
        try:
            experiment = get_experiment(conn, experiment_id)
            if experiment is None:
                raise KeyError(f"experiment {experiment_id} not found")
            strategy = experiment.get("strategy") or {}
            if strategy.get("type") != "simple":
                raise ValueError(f"experiment {experiment_id} strategy is not simple")
            missing = [key for key in ("start", "model", "new_model", "quick")
                       if key not in strategy]
            if missing:
                raise ValueError(f"simple strategy lacks: {', '.join(missing)}")
            if not experiment.get("build_id") or not experiment.get("model_ids"):
                raise ValueError("simple experiment needs a build and a model")
            fields: dict[str, Any] = {"status": "running", "error": None,
                                      "finished_at": None}
            if not experiment.get("started_at"):
                fields["started_at"] = utcnow()
            self._set_status(conn, experiment_id, "running", fields)
            self.notify()
            return {"experiment_id": experiment_id, "status": "running", "mode": "simple",
                    "budget": max_trials(strategy["new_model"], strategy["quick"])}
        finally:
            conn.close()

    def gpu_holders(self) -> list[dict[str, Any]]:
        """Programs that would make a trial wait, by the preflight's own check
        (llama-swap, or a llama.cpp program the lab did not start)."""
        scan = getattr(self.runner, "process_scan", None)
        if scan is None:
            return []
        return preflight_mod.detect_holders(scan(), getattr(self.runner, "active_pids", set()))

    def _ask_simple(self) -> None:
        """Queue the next trial of each running simple experiment that has none
        in flight, or store its verdict and complete it. An error pauses the
        experiment, as a failed Bayesian ask does."""
        conn = connect(self.db_path)
        try:
            for exp in list_experiments(conn):
                strategy = exp.get("strategy") or {}
                experiment_id = int(exp["id"])
                if (exp["status"] != "running" or strategy.get("type") != "simple"
                        or "verdict" in strategy
                        or count_active_trials(conn, experiment_id)):
                    continue
                try:
                    self._advance_simple(conn, exp, strategy)
                except Exception as exc:
                    logger.exception("simple search failed for experiment %d", experiment_id)
                    self._pause_on_ask_error(conn, experiment_id, (
                        f"experiment {experiment_id}: search failed "
                        f"({type(exc).__name__}: {exc})"))
        finally:
            conn.close()

    def _advance_simple(self, conn, exp: dict[str, Any],
                        strategy: dict[str, Any]) -> None:
        experiment_id = int(exp["id"])
        build = get_build(conn, exp["build_id"])
        model = get_model(conn, exp["model_ids"][0])
        if build is None or model is None:
            raise ValueError("the experiment's build or model no longer exists")
        modules = list(exp["modules"])
        bundle = gate.build_bundle(
            self.config, build=build, build_id=exp["build_id"], model=model,
            modules=modules, devices=list(exp.get("devices") or []),
            allow_igpu=bool(exp.get("allow_igpu")), strategy=strategy)
        budgets = strategy.get("budgets")

        def fits(settings: dict[str, Any]) -> bool | None:
            # Stored budgets, never today's free memory: a replay must agree.
            if budgets is None or bundle.tensors is None:
                return None
            estimate = estimate_placement(bundle.facts, bundle.tensors, settings,
                                          sidecars=model.get("sidecar_files") or [])
            return (budgets["vram_floor_mb"] <= estimate["vram_peak_mb"]
                    <= budgets["vram_budget_mb"]
                    and estimate["ram_peak_mb"] <= budgets["ram_budget_mb"])

        trials = self._search_trials(conn, experiment_id, strategy)
        step = next_step(strategy["start"], ModelShape(**strategy["model"]),
                         new_model=strategy["new_model"], quick=strategy["quick"],
                         fits=fits, trials=trials)
        if isinstance(step, Verdict):
            self._set_status(conn, experiment_id, "completed", {
                "finished_at": utcnow(),
                "strategy": {**strategy, "verdict": asdict(step)}})
            return
        strategy = {**strategy, "now": step.stage}  # for the progress display
        update_experiment(conn, experiment_id, {"strategy": strategy})
        result = gate.gate_config(step.settings, bundle)
        # The search judges the estimate itself (``fits``).
        violations = [v for v in result.violations if v["rule"] != "placement_budget"]
        if violations and not strategy["new_model"]:
            # What runs today is proof enough: the current settings are never
            # rejected, and nothing else for a rule they break themselves.
            current = trials[0].settings if trials else step.settings
            today = {v["rule"] for v in gate.gate_config(current, bundle).violations}
            violations = ([] if step.settings == current else
                          [v for v in violations if v["rule"] not in today])
        if violations:
            self._reject(conn, experiment_id, step.settings,
                         violations[0]["failure_reason"], violations[0]["excerpt"],
                         placement=result.placement)
            return
        insert_trial(conn, {
            "experiment_id": experiment_id,
            "model_id": model["id"],
            "config": {**step.settings, "device": result.device, "modules": modules},
            "config_hash": result.config_hash,
            "placement": result.placement,
        })

    def _search_trials(self, conn, experiment_id: int,
                       strategy: dict[str, Any]) -> list[Trial]:
        """The finished trials as the search sees them, oldest first. Left out:
        manual reruns, rows that never measured because of a restart or a busy
        GPU, and rows dropped by a shutdown or an experiment cancel."""
        dropped = set(strategy.get("dropped_trials") or [])
        total_vram = strategy.get("vram_total_mb")
        trials = []
        for row in list_trials(conn, experiment_id=experiment_id):
            if (int(row["id"]) in dropped or row["rerun_of_trial_id"]
                    or row["failure_reason"] in RETRYABLE_FAILURE_REASONS):
                continue
            memory = telemetry_values(list_resource_samples(
                conn, int(row["id"]), limit=RESOURCE_SAMPLE_CAP))
            peak = memory.get("vram_peak_mb")
            trials.append(Trial(
                settings={key: value for key, value in row["config"].items()
                          if key not in ("device", "modules")},
                ok=row["status"] == "completed",
                score=metric_value(list_measurements(conn, int(row["id"])), "step_s"),
                free_vram_mib=(None if peak is None or total_vram is None
                               else total_vram - peak),
                free_ram_mib=memory.get("ram_min_available_mb"),
                over_limit=over_limit(peak, row.get("vram_baseline_mb"),
                                      strategy.get("vram_limit_mb"))))
        return trials

    def _drop_from_search(self, conn, experiment_id: int, trial_ids: list[int]) -> None:
        """Make a simple search ask again for trials that were stopped from
        outside, instead of counting them as failed."""
        exp = get_experiment(conn, experiment_id)
        strategy = (exp or {}).get("strategy") or {}
        if strategy.get("type") != "simple" or not trial_ids:
            return
        dropped = (strategy.get("dropped_trials") or []) + trial_ids
        update_experiment(conn, experiment_id,
                          {"strategy": {**strategy, "dropped_trials": dropped}})

    # ------------------------------------------------------------------ worker

    async def _worker(self) -> None:
        while not self._stop.is_set():
            self._wakeup.clear()
            if self.paused or self.halted:
                await self._idle_wait()
                continue
            self._ask_bayesian()
            self._ask_simple()
            group = self._next_group()
            if not group:
                self._sync_idle()
                await self._idle_wait()
                continue
            await self._run_group(group)
            self._emit("queue.state", self.state_dict())

    async def _idle_wait(self) -> None:
        stop_task = asyncio.create_task(self._stop.wait())
        wake_task = asyncio.create_task(self._wakeup.wait())
        _, pending = await asyncio.wait([stop_task, wake_task], timeout=POLL_INTERVAL_S)
        for task in pending:
            task.cancel()

    def _next_group(self) -> list[dict[str, Any]]:
        """Front-of-queue group: the oldest queued trial plus following trials
        of the same experiment/model/device that are throughput-only (batch
        candidates per SPEC 5.4 step 3). Server-module trials never batch."""
        conn = connect(self.db_path)
        try:
            queued = list_trials(conn, status="queued", limit=500)
            blocked = {int(e["id"]) for e in list_experiments(conn)
                       if e["status"] in ("paused", "cancelled")}
        finally:
            conn.close()
        # M5: trials of paused/cancelled experiments never dequeue (the
        # per-experiment max-failures pause); a no-op for M2/M4 flows, where the
        # worker is globally paused or cancel marks queued trials cancelled.
        queued = [t for t in queued if int(t["experiment_id"]) not in blocked]
        if not queued:
            return []
        first = queued[0]
        cfg0 = first.get("config") or {}
        if any(m != "throughput" for m in (cfg0.get("modules") or ["throughput"])):
            return [first]
        group = [first]
        for trial in queued[1:]:
            if trial["experiment_id"] != first["experiment_id"]:
                break
            cfg = trial.get("config") or {}
            if any(m != "throughput" for m in (cfg.get("modules") or ["throughput"])):
                break
            if trial.get("model_id") != first.get("model_id"):
                break
            if cfg.get("device") != cfg0.get("device"):
                break
            group.append(trial)
        return group

    async def _run_group(self, group: list[dict[str, Any]]) -> None:
        self._current = int(group[0]["id"])
        self._emit("queue.state", self.state_dict())
        try:
            batch_fn = getattr(self.runner, "run_batch", None)
            if len(group) >= 2 and batch_fn is not None:
                results = await batch_fn(group, self._emit)
            else:
                results = [await self.runner.run_trial(group[0], self._emit)]
        except Exception as exc:  # runner bug: fail the group, keep the queue alive
            results = self._fail_group(group, exc)
        finally:
            self._current = None
        for result in results:
            self._after_trial(result)

    def _fail_group(self, group: list[dict[str, Any]], exc: Exception) -> list[TrialResult]:
        results = []
        for trial in group:
            trial_id = int(trial["id"])
            conn = connect(self.db_path)
            try:
                current = get_trial(conn, trial_id)
                if current and current["status"] in ("completed", "failed", "cancelled"):
                    results.append(TrialResult(trial_id=trial_id,
                                               status=current["status"]))
                    continue
                update_trial(conn, trial_id, {
                    "status": "failed", "failure_reason": "other",
                    "failure_excerpt": f"runner error: {exc}"[:4000],
                    "finished_at": utcnow(),
                })
            finally:
                conn.close()
            self._emit("trial.status", {"trial_id": trial_id, "status": "failed",
                                        "failure_reason": "other"})
            results.append(TrialResult(trial_id=trial_id, status="failed",
                                       failure_reason="other", failure_excerpt=str(exc)))
        return results

    def _after_trial(self, result: TrialResult) -> None:
        conn = connect(self.db_path)
        try:
            trial = get_trial(conn, result.trial_id)
            if trial is None:
                return
            if get_setting(conn, "needs_recovery"):
                self._halt("needs_recovery: VRAM did not return to baseline after a trial",
                           kind="needs_recovery")
            elif result.failure_reason == "precondition_failed":
                self._halt(f"precondition failed for trial {result.trial_id}: "
                           f"{result.failure_excerpt}", kind="precondition")
            self._tell_bayesian(conn, int(trial["experiment_id"]), int(trial["id"]))
            self._sync_experiment(conn, int(trial["experiment_id"]))
        finally:
            conn.close()

    def _tell_bayesian(self, conn, experiment_id: int, trial_id: int) -> None:
        """Tell one terminal trial to its Bayesian study (SPEC §7.3: values when
        completed with all objective metrics, FAIL otherwise), then pause the
        experiment when failed trials reach ``max_failures_fraction`` of the
        budget (plan-m5: ``system.alert`` kind ``max_failures``, once)."""
        exp = get_experiment(conn, experiment_id)
        if exp is None or (exp.get("strategy") or {}).get("type") != "bayesian":
            return
        build = get_build(conn, exp["build_id"]) if exp.get("build_id") else None
        model = get_model(conn, exp["model_ids"][0]) if exp.get("model_ids") else None
        manager = BayesianManager(exp, app_config=self.config, db_path=self.db_path,
                                  build=build, model=model)
        manager.tell(trial_id)
        strategy = exp.get("strategy") or {}
        budget = int(strategy.get("count") or 0)
        if budget <= 0 or experiment_id in self._mf_paused:
            return
        failures = sum(1 for t in list_trials(conn, experiment_id=experiment_id)
                       if t["status"] in TERMINAL_FAIL_STATUSES)
        if failures >= budget * self.config.max_failures_fraction:
            self._mf_paused.add(experiment_id)
            self._set_status(conn, experiment_id, "paused")
            self._emit("system.alert", {"kind": "max_failures",
                                        "experiment_id": experiment_id, "message": (
                f"experiment {experiment_id}: {failures} failed trials reached "
                f"max_failures_fraction {self.config.max_failures_fraction} of the "
                f"budget {budget}; experiment paused")})

    # ------------------------------------------------------------------ watchdog

    async def _watchdog_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=WATCHDOG_INTERVAL_S)
                break
            except asyncio.TimeoutError:
                pass
            if self._current is None or self.halted:
                continue
            offenders = preflight_mod.detect_holders(
                self.runner.process_scan(), self.runner.active_pids)
            if offenders:
                first = offenders[0]
                self._halt(f"precondition broke mid-run: PID {first['pid']} "
                           f"({first['kind']}): {first['cmdline']}", kind="precondition")

    # ------------------------------------------------------------------ halt/pause

    def _halt(self, message: str, kind: str = "precondition") -> None:
        if self.halted:
            return
        self.halted = True
        self._emit("system.alert", {"kind": kind, "message": message})
        conn = connect(self.db_path)
        try:
            for exp in list_experiments(conn):
                if exp["status"] in ("running", "starting") and \
                        count_active_trials(conn, int(exp["id"])):
                    self._set_status(conn, int(exp["id"]), "paused")
        finally:
            conn.close()
        self._emit("queue.state", self.state_dict())

    def pause(self) -> None:
        """Finish the current trial, then stop dequeuing (A11)."""
        self.paused = True
        self.notify()
        self._emit("queue.state", self.state_dict())

    def resume(self) -> None:
        self.paused = False
        self.halted = False
        self._mf_paused.clear()  # an explicit resume lifts every max-failures pause
        conn = connect(self.db_path)
        try:
            for exp in list_experiments(conn):
                if exp["status"] == "paused" and count_active_trials(conn, int(exp["id"])):
                    self._set_status(conn, int(exp["id"]), "running")
        finally:
            conn.close()
        self.notify()
        self._emit("queue.state", self.state_dict())

    # ------------------------------------------------------------------ resume/rerun (M4)

    def resume_experiment(self, experiment_id: int) -> dict[str, Any]:
        """M4 resume semantics (plan-m4 decision), extended: re-queue this
        experiment's ``cancelled`` trials and ``failed`` trials whose reason is
        retryable (``taxonomy.RETRYABLE_FAILURE_REASONS``: app_restart, and
        precondition_failed — a busy GPU at preflight, added because the
        beginner flow needs a retry once the GPU frees; plan-m4 listed only
        app_restart/cancelled). Completed configs are skipped by config_hash
        (nothing re-runs what completed); then the global queue resume clears
        pause/halt. M5: a paused bayesian experiment with budget remaining
        (max-failures, ask-error or post-restart pauses) is set back to running
        so the ask-tell search continues and any recorded error lifts (the
        worker settles it completed when done). A ``simple`` experiment
        re-queues nothing: its search asks again for what did not measure.
        Returns ``{experiment_id, requeued, skipped}``."""
        conn = connect(self.db_path)
        try:
            experiment = get_experiment(conn, experiment_id)
            if experiment is None:
                raise KeyError(f"experiment {experiment_id} not found")
            self._mf_paused.discard(experiment_id)
            completed_hashes = completed_by_hash(conn, experiment_id)
            requeued: list[int] = []
            skipped: list[int] = []
            simple = (experiment.get("strategy") or {}).get("type") == "simple"
            rows = [] if simple else list_trials(conn, experiment_id=experiment_id)
            for trial in rows:
                resumable = (
                    trial["status"] == "cancelled"
                    or (trial["status"] == "failed"
                        and trial["failure_reason"] in RETRYABLE_FAILURE_REASONS)
                )
                if not resumable:
                    continue
                if trial["config_hash"] and trial["config_hash"] in completed_hashes:
                    skipped.append(completed_hashes[trial["config_hash"]])
                    continue
                update_trial(conn, int(trial["id"]), {
                    "status": "queued", "failure_reason": None,
                    "failure_excerpt": None, "started_at": None, "finished_at": None,
                })
                requeued.append(int(trial["id"]))
            self.resume()  # global: clears pause/halt, paused experiments -> running
            if requeued and experiment["status"] in ("created", "paused", "completed"):
                self._set_status(conn, experiment_id, "running", {"finished_at": None})
            if experiment["status"] == "paused" and self._search_remains(conn, experiment):
                # M5: a paused bayesian or simple search with work left resumes -
                # max-failures pauses, ask-error pauses (experiments.error) and
                # post-restart pauses all lift; a still-broken config fails
                # again and re-pauses with a fresh error.
                self._set_status(conn, experiment_id, "running",
                                 {"finished_at": None, "error": None})
            self.notify()
            return {"experiment_id": experiment_id, "requeued": requeued, "skipped": skipped}
        finally:
            conn.close()

    def rerun_trial(self, trial_id: int) -> dict[str, Any]:
        """Explicit rerun (SPEC §5.4/§7.3): a NEW trial with
        ``rerun_of_trial_id``, same config_hash, bypassing the completed-config
        dedupe (it is inserted directly, never re-gated)."""
        conn = connect(self.db_path)
        try:
            trial = get_trial(conn, trial_id)
            if trial is None:
                raise KeyError(f"trial {trial_id} not found")
            new_id = insert_trial(conn, {
                "experiment_id": trial["experiment_id"],
                "model_id": trial["model_id"],
                "config": trial["config"],
                "config_hash": trial["config_hash"],
                "rerun_of_trial_id": trial_id,
                "placement": trial.get("placement"),
            })
            self.notify()
            return {"trial_id": new_id, "rerun_of_trial_id": trial_id,
                    "status": "queued"}
        finally:
            conn.close()

    # ------------------------------------------------------------------ cancel

    def cancel_trial(self, trial_id: int) -> dict[str, Any]:
        conn = connect(self.db_path)
        try:
            trial = get_trial(conn, trial_id)
            if trial is None:
                raise KeyError(f"trial {trial_id} not found")
            if trial["status"] == "queued":
                update_trial(conn, trial_id, {"status": "cancelled",
                                              "failure_reason": "cancelled",
                                              "finished_at": utcnow()})
                self._sync_experiment(conn, int(trial["experiment_id"]))
                self.notify()
                return {"trial_id": trial_id, "status": "cancelled", "queued": True}
            if trial["status"] in ("starting", "running", "warmup"):
                self.runner.cancel(trial_id)
                return {"trial_id": trial_id, "status": "cancelling", "running": True}
            return {"trial_id": trial_id, "status": trial["status"]}
        finally:
            conn.close()

    def cancel_experiment(self, experiment_id: int) -> dict[str, Any]:
        conn = connect(self.db_path)
        try:
            experiment = get_experiment(conn, experiment_id)
            if experiment is None:
                raise KeyError(f"experiment {experiment_id} not found")
            cancelled_ids = cancel_experiment_trials(conn, experiment_id)
            self._set_status(conn, experiment_id, "cancelled", {"finished_at": utcnow()})
            running = []
            if self._current is not None:
                current = get_trial(conn, self._current)
                if (current and current["experiment_id"] == experiment_id
                        and current["status"] in ("starting", "running", "warmup")):
                    running = [self._current]
                    self.runner.cancel(self._current)
            self._drop_from_search(conn, experiment_id, cancelled_ids + running)
            self.notify()
            return {"experiment_id": experiment_id, "cancelled_trials": cancelled_ids}
        finally:
            conn.close()

    # ------------------------------------------------------------------ state

    def _set_status(self, conn, experiment_id: int, status: str,
                    extra: dict[str, Any] | None = None) -> None:
        fields: dict[str, Any] = {"status": status}
        if extra:
            fields.update(extra)
        update_experiment(conn, experiment_id, fields)
        self._emit("experiment.status", {"experiment_id": experiment_id, "status": status})

    def _sync_experiment(self, conn, experiment_id: int) -> None:
        if experiment_id in self._mf_paused:
            return  # max-failures pause is sticky until an explicit resume
        exp = get_experiment(conn, experiment_id)
        if exp is None or exp["status"] in ("cancelled", "completed"):
            return
        if exp.get("error"):
            return  # ask-error pause is sticky until resume/start clears it
        active = count_active_trials(conn, experiment_id)
        if (exp["status"] == "created" and active == 0
                and not list_trials(conn, experiment_id=experiment_id, limit=1)):
            return  # never started, no trials: nothing to settle
        if self.halted or self.paused:
            if active:
                if exp["status"] != "paused":
                    self._set_status(conn, experiment_id, "paused")
            elif not self._search_remains(conn, exp):
                # No pending work: settle even while halted/paused. The halt
                # branch used to no-op here, so an experiment whose last trial
                # failed (batch groups fail together, leaving active == 0) stayed
                # "running" forever — the stale status the user reported.
                self._set_status(conn, experiment_id, "completed",
                                 {"finished_at": utcnow()})
        elif active:
            if exp["status"] != "running":
                self._set_status(conn, experiment_id, "running")
        elif self._search_remains(conn, exp):
            if exp["status"] != "running":
                self._set_status(conn, experiment_id, "running")
        else:
            self._set_status(conn, experiment_id, "completed", {"finished_at": utcnow()})

    def _search_remains(self, conn, exp: dict[str, Any]) -> bool:
        """True while a search has asks to make even with no trial in flight: a
        simple experiment without a verdict, or a Bayesian one whose study has
        told fewer trials than its budget (validity-rejected and deduped asks
        are told without a trial row). The search, not the trial rows, decides
        when it is done."""
        strategy = exp.get("strategy") or {}
        if strategy.get("type") == "simple":
            return "verdict" not in strategy
        if strategy.get("type") != "bayesian":
            return False
        build = get_build(conn, exp["build_id"]) if exp.get("build_id") else None
        if build is None:
            return False
        model = (get_model(conn, exp["model_ids"][0])
                 if exp.get("model_ids") else None)
        try:
            manager = BayesianManager(exp, app_config=self.config,
                                      db_path=self.db_path, build=build,
                                      model=model)
        except ValueError:
            return False
        return manager.told_count < manager.budget

    def _sync_idle(self) -> None:
        conn = connect(self.db_path)
        try:
            for exp in list_experiments(conn):
                # "created" is synced too: an experiment whose trials were
                # queued while the queue was halted, then failed, must settle
                # out of "created" instead of sitting stale forever.
                if exp["status"] in ("running", "starting", "paused", "created"):
                    self._sync_experiment(conn, int(exp["id"]))
        finally:
            conn.close()

    def state_dict(self) -> dict[str, Any]:
        conn = connect(self.db_path)
        try:
            queued = [int(t["id"]) for t in list_trials(conn, status="queued", limit=500)]
        finally:
            conn.close()
        return {
            "paused": self.paused,
            "halted": self.halted,
            "current_trial_id": self._current,
            "queued_trial_ids": queued,
            "gpu_lock": {
                "available": self.runner.gpu_lock.available(),
                "holder": self.runner.gpu_lock.holder,
            },
        }