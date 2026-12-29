"""Bayesian optimization via Optuna ask-and-tell (SPEC §7.2/§7.3, plan-m5
deliverable 1).

One study per experiment (``exp-<id>``) in the RDB storage ``data/optuna.db``;
TPE for a single objective, NSGA-II for several. The sampler seed is stored on
the experiment strategy JSON so a restart resumes the same study. The budget is
``strategy.count`` TOLD trials: validity-rejected asks (tell FAIL + re-ask, no
trial row) and duplicate-config cached tells count against it too.

Two documented deviations from a literal reading of SPEC §7.2/§7.4:

- **Validity filtering is a rejection re-sample loop around ``ask()``** (tell
  FAIL, re-ask), NOT Optuna's param-based ``constraints_func``: the registry
  rules need build/device/placement context a params-only ``constraints_func``
  cannot see. Which path ran is reported per ask (``gate`` in the result).
- **Measurement constraints are penalised at tell time**, not passed to
  ``constraints_func``: an infeasible completed trial is told a large offset
  (~1e9) so a feasible point always beats it. The trial stays ``completed``.

A trial missing an objective metric is told FAIL, never 0 (SPEC §7.3).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import optuna
from optuna.samplers import NSGAIISampler, TPESampler
from optuna.trial import TrialState

from .. import gate
from .. import placement as placement_mod
from ..benchmarks import metric_value, telemetry_values
from ..config import Config
from ..db import connect
from ..db.repo import (
    RESOURCE_SAMPLE_CAP,
    completed_by_hash,
    insert_trial,
    list_measurements,
    list_resource_samples,
    list_trials,
    update_experiment,
)
from ..taxonomy import TERMINAL_FAIL_STATUSES
from .pareto import objective_values, pareto_front
from .pruning import effective_constraints, violated_constraints
from .space import values_for

optuna.logging.set_verbosity(optuna.logging.WARNING)

STUDY_NAME_PREFIX = "exp-"
# Rejection re-sample cap per ask cycle and consecutive-dedupe cap (plan-m5):
# a space that is mostly invalid / already-completed cannot spin forever.
MAX_ASK_RETRIES = 200
MAX_DEDUPE_ROUNDS = 25
# Infeasible completed trials are told this far off so feasible always wins.
INFEASIBLE_OFFSET = 1e9


def study_name(experiment_id: int) -> str:
    return f"{STUDY_NAME_PREFIX}{experiment_id}"


def resolve_seed(strategy: dict[str, Any] | None, app_config: Config) -> int:
    """Experiment seed wins, then config.optuna_seed, then a fresh random seed
    (the caller stores a freshly generated one so restarts resume identically)."""
    seed = (strategy or {}).get("seed")
    if seed is not None:
        return int(seed)
    if app_config.optuna_seed is not None:
        return int(app_config.optuna_seed)
    return random.randint(0, 2**31 - 1)


def build_sampler(objectives: list[dict[str, Any]], seed: int,
                  n_startup_trials: int) -> Any:
    """TPE for <= 1 objective, NSGA-II for several (SPEC §7.2). NSGA-II is
    population-based, so ``n_startup_trials`` does not apply to it."""
    if len(objectives) <= 1:
        return TPESampler(n_startup_trials=n_startup_trials, seed=seed)
    return NSGAIISampler(seed=seed)


def suggest_config(trial: Any, space: dict[str, Any]) -> dict[str, Any]:
    """Sample every non-fixed space param through the trial's suggest_* (sorted
    key order, deterministic). Fixed params are applied by :func:`full_config`."""
    sampled: dict[str, Any] = {}
    for key in sorted(space):
        spec = space[key]
        kind = spec.get("type")
        if kind == "fixed":
            continue
        if kind == "choice":
            sampled[key] = trial.suggest_categorical(key, list(spec["values"]))
        elif kind == "int_range":
            sampled[key] = trial.suggest_int(key, int(spec["lo"]), int(spec["hi"]),
                                             step=int(spec.get("step", 1)))
        elif kind == "log_int_range":
            sampled[key] = trial.suggest_categorical(key, values_for(spec))
        elif kind == "float_range":
            sampled[key] = trial.suggest_float(key, float(spec["lo"]), float(spec["hi"]),
                                               step=float(spec["step"]))
        else:
            raise ValueError(f"unknown space param type {kind!r} for {key!r}")
    return sampled


def full_config(space: dict[str, Any], sampled: dict[str, Any]) -> dict[str, Any]:
    """Sampled params plus every fixed value (fixed params are never suggested)."""
    config = dict(sampled)
    for key, spec in space.items():
        if spec.get("type") == "fixed":
            config[key] = spec["value"]
    return config


class BayesianManager:
    """Ask-and-tell study manager for one bayesian experiment (plan-m5).

    Constructed per ask/tell operation by the queue; the study is loaded from
    the RDB each time (``load_if_exists``), which is what makes resume work.
    """

    def __init__(self, experiment: dict[str, Any], *, app_config: Config,
                 db_path: str | Path, build: dict[str, Any] | None = None,
                 model: dict[str, Any] | None = None):
        self.experiment = experiment
        self.app_config = app_config
        self.db_path = Path(db_path)
        self.build = build or {}
        self.model = model
        self.space = experiment.get("space") or {}
        self.objectives = list(experiment.get("objectives") or [])
        self.constraints = list(experiment.get("constraints") or [])
        self.modules = list(experiment.get("modules") or ["throughput"])
        self.strategy = experiment.get("strategy") or {}
        self.budget = int(self.strategy.get("count") or 0)
        if not self.objectives:
            raise ValueError("bayesian strategy needs at least one objective")
        if self.budget <= 0:
            raise ValueError("bayesian strategy needs count > 0")
        self.seed = resolve_seed(self.strategy, app_config)
        self.optuna_db_path = Path(app_config.data_dir) / "optuna.db"
        # One read-only header read per manager (SPEC §5.3); unreadable -> no
        # placement -> the budget rule skips.
        self.bundle = gate.build_bundle(
            app_config, build=self.build, build_id=experiment.get("build_id"),
            model=model, modules=self.modules,
            devices=list(experiment.get("devices") or []),
            allow_igpu=bool(experiment.get("allow_igpu")),
            strategy=self.strategy,
        )
        self.study = self._open_study()

    # ------------------------------------------------------------------ study

    def _open_study(self) -> Any:
        storage = f"sqlite:///{self.optuna_db_path}"
        directions = [obj.get("direction", "maximize") for obj in self.objectives]
        name = study_name(int(self.experiment["id"]))
        if len(directions) == 1:
            study = optuna.create_study(study_name=name, storage=storage,
                                        direction=directions[0],
                                        load_if_exists=True)
        else:
            study = optuna.create_study(study_name=name, storage=storage,
                                        directions=directions, load_if_exists=True)
        # Optuna does not persist sampler RNG state, and a manager is built per
        # ask/tell from the RDB. Re-seeding each manager with the same seed
        # would replay the study's opening draws as duplicates (cached tells
        # burn the budget). Offset by the trials already in the study: the
        # sequence advances with the study and resumes identically on restart.
        study.sampler = build_sampler(self.objectives,
                                      self.seed + len(study.trials),
                                      self.app_config.optuna_n_startup_trials)
        return study

    @property
    def told_count(self) -> int:
        """Trials already told to the study (COMPLETE or FAIL); the budget counts
        these, including validity-rejected FAILs and dedupe cached tells."""
        return sum(1 for t in self.study.trials
                   if t.state in (TrialState.COMPLETE, TrialState.FAIL))

    # ------------------------------------------------------------------ ask

    def ask_next(self) -> dict[str, Any] | None:
        """Ask the next queueable config: validity-gated (rejection re-sample)
        and dedupe-aware. Inserts ONE trial row and returns it, or None when the
        budget is exhausted or a cap is hit. Validity-rejected and deduped asks
        are told to the study but create NO trial row (sampler-internal)."""
        self.rejected_asks = 0
        self.last_violations: list[dict[str, Any]] = []
        conn = connect(self.db_path)
        try:
            completed_hashes = completed_by_hash(conn, int(self.experiment["id"]))
        finally:
            conn.close()
        retries = 0
        dedupe_streak = 0
        while self.told_count < self.budget:
            optuna_trial = self.study.ask()
            config = full_config(self.space, suggest_config(optuna_trial, self.space))
            # Experiment-level bench token defaults (007): fill in configs that
            # do not carry them; a sampled value wins.
            for key in ("n_prompt", "n_gen"):
                value = self.experiment.get(key)
                if value is not None:
                    config.setdefault(key, value)
            result = gate.gate_config(config, self.bundle)
            if result.violations:
                self.rejected_asks += 1
                self.last_violations = result.violations
                self.study.tell(optuna_trial.number, state=TrialState.FAIL)
                retries += 1
                if retries >= MAX_ASK_RETRIES:
                    return None
                continue
            if result.config_hash in completed_hashes:
                self._tell_cached(optuna_trial.number, completed_hashes[result.config_hash])
                dedupe_streak += 1
                if dedupe_streak >= MAX_DEDUPE_ROUNDS:
                    return None
                continue
            dedupe_streak = 0
            trial_id = self._insert_trial(config, result, optuna_trial.number)
            return {"trial_id": trial_id, "optuna_trial_number": optuna_trial.number,
                    "config": {**config, "device": result.device, "modules": self.modules},
                    "gate": "validity-registry"}
        return None

    def _device(self, config: dict[str, Any]) -> str:
        return gate.resolve_device(config, self.experiment.get("devices"),
                                   self.app_config.default_devices,
                                   list(self.bundle.device_by_name.values()))

    def _budgets(self, device_by_name: dict[str, dict[str, Any]]) -> dict[str, int] | None:
        entry = device_by_name.get(self._device({}))
        return placement_mod.resolve_budgets(self.app_config, entry,
                                             self.app_config.proc_root)

    def _insert_trial(self, config: dict[str, Any], result: gate.GateResult,
                      optuna_trial_number: int) -> int:
        conn = connect(self.db_path)
        try:
            return insert_trial(conn, {
                "experiment_id": int(self.experiment["id"]),
                "model_id": self.model["id"] if self.model else None,
                "config": {**config, "device": result.device,
                           "modules": self.modules},
                "config_hash": result.config_hash,
                "placement": result.placement,
                "optuna_trial_number": optuna_trial_number,
            })
        finally:
            conn.close()

    # ------------------------------------------------------------------ tell

    def _tell_cached(self, optuna_trial_number: int, cached_trial_id: int) -> None:
        """A duplicate config_hash: tell the cached trial's result immediately,
        never re-run (zero subprocesses)."""
        conn = connect(self.db_path)
        try:
            cached = next((t for t in list_trials(conn, experiment_id=int(self.experiment["id"]))
                           if int(t["id"]) == cached_trial_id), None)
            if cached is None:
                self.study.tell(optuna_trial_number, state=TrialState.FAIL)
                return
            values = self._values_for_trial(conn, cached)
        finally:
            conn.close()
        if values is None:
            self.study.tell(optuna_trial_number, state=TrialState.FAIL)
        else:
            self._tell_values(optuna_trial_number, values)

    def tell(self, trial_id: int) -> None:
        """Tell one terminal trial to the study: values when completed with all
        objective metrics, FAIL otherwise (failed/cancelled/pruned/timeout, or a
        missing objective metric — never 0). Recomputes the Pareto front for
        multi-objective completed trials."""
        conn = connect(self.db_path)
        try:
            trial = next((t for t in list_trials(conn, experiment_id=int(self.experiment["id"]))
                          if int(t["id"]) == trial_id), None)
            if trial is None or trial.get("optuna_trial_number") is None:
                return
            number = int(trial["optuna_trial_number"])
            status = trial["status"]
            if status in TERMINAL_FAIL_STATUSES:
                self.study.tell(number, state=TrialState.FAIL)
                return
            values = self._values_for_trial(conn, trial)
            if values is None:
                self.study.tell(number, state=TrialState.FAIL)
                return
            self._tell_values(number, values)
            if len(self.objectives) > 1 and status == "completed":
                self._recompute_pareto(conn)
        finally:
            conn.close()

    def _values_for_trial(self, conn, trial: dict[str, Any]) -> list[float] | None:
        """The trial's objective vector (median over repetitions, SPEC §7.3),
        penalised when infeasible. None when any objective metric is missing."""
        measurements = list_measurements(conn, int(trial["id"]))
        samples = list_resource_samples(conn, int(trial["id"]), limit=RESOURCE_SAMPLE_CAP)
        telemetry = telemetry_values(samples)
        metric_lookup: dict[str, float | None] = {}
        for obj in self.objectives:
            metric = obj.get("metric")
            metric_lookup[metric] = (telemetry.get(metric)
                                    if metric in telemetry
                                    else metric_value(measurements, metric))
        values = objective_values(trial, self.objectives, metric_lookup)
        if any(value is None for value in values):
            return None
        if self._violated(conn, trial, measurements, telemetry):
            values = self._penalise(values)
        return [float(v) for v in values]

    def _violated(self, conn, trial: dict[str, Any],
                  measurements: list[dict[str, Any]],
                  telemetry: dict[str, float]) -> list[dict[str, Any]]:
        constraints = self._effective_constraints()
        metric_values: dict[str, float | None] = {}
        for constraint in constraints:
            metric = constraint["metric"]
            metric_values[metric] = (telemetry.get(metric)
                                    if metric in telemetry
                                    else metric_value(measurements, metric))
        return violated_constraints(metric_values, constraints)

    def _effective_constraints(self) -> list[dict[str, Any]]:
        device_by_name = {d.get("device"): d
                          for d in ((self.build or {}).get("devices") or [])
                          if isinstance(d, dict)}
        budgets = self._budgets(device_by_name)
        return effective_constraints(
            self.constraints, budgets=budgets,
            margin_mb=self.app_config.placement_margin_mb,
            ram_free_floor_mb=self.app_config.ram_free_floor_mb,
        )

    def _penalise(self, values: list[float]) -> list[float]:
        out = []
        for value, obj in zip(values, self.objectives):
            direction = obj.get("direction", "maximize")
            out.append(value - INFEASIBLE_OFFSET if direction == "maximize"
                       else value + INFEASIBLE_OFFSET)
        return out

    def _tell_values(self, number: int, values: list[float]) -> None:
        if len(self.objectives) == 1:
            self.study.tell(number, values=values[0])
        else:
            self.study.tell(number, values=values)

    def _recompute_pareto(self, conn) -> None:
        directions = [obj.get("direction", "maximize") for obj in self.objectives]
        points: list[tuple[int, list[float]]] = []
        for trial in list_trials(conn, experiment_id=int(self.experiment["id"])):
            if trial["status"] != "completed":
                continue
            values = self._values_for_trial(conn, trial)
            if values is None:
                continue
            points.append((int(trial["id"]), values))
        front = pareto_front(points, directions)
        update_experiment(conn, int(self.experiment["id"]), {"pareto": front})
