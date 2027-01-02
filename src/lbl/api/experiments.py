"""Experiment endpoints (SPEC §9.1): GET/POST/PATCH/DELETE /api/experiments
plus the start bridge, pause/resume/cancel, the review/estimate endpoints
(plan-m4 deliverable 3) and the starter presets (plan-m4 deliverable 5).

M4: experiments carry space/strategy/objectives/constraints/modules/repetitions/
allow_igpu. ``POST /api/experiments/{id}/start`` with an explicit ``configs``
body keeps the M2 bridge (one trial per config, empty body + empty space = one
default trial); an empty body with a non-empty space expands it through the
grid/random strategy instead. ``POST /api/experiments/{id}/resume`` re-queues
the experiment's cancelled trials and failed trials with a retryable reason
(taxonomy.RETRYABLE_FAILURE_REASONS: app_restart, precondition_failed;
completed configs are skipped by config_hash) plus the global queue resume.
Pause/cancel map to the global M2 queue (one GPU worker); cancel is
experiment-scoped.

M5 (plan-m5): the staging validator (module order + constraint metrics,
SPEC §7.4) runs at create/patch; a ``bayesian`` strategy starts through the
queue's ask-tell path (no upfront expansion); ``POST /api/experiments/{id}
/remeasure-top-k`` re-measures the top-K configs with more repetitions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import optuna
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from .. import gate
from ..config import Config
from ..db import connect
from ..db.repo import (
    count_active_trials,
    get_build,
    get_experiment,
    get_model,
    insert_trial,
    list_experiments,
    list_trials,
    update_experiment,
)
from ..db.repo import create_experiment as insert_experiment
from ..db.repo import delete_experiment as delete_experiment_cascade
from ..optimizer import build_configs
from ..optimizer.bayesian import study_name
from ..optimizer.pruning import validate_staging
from ..ranking import rank_trials
from ..services import experiments as experiments_service
from ..services import simple
from ..services.presets import list_presets

router = APIRouter()


class ExperimentIn(BaseModel):
    name: str
    description: str = ""
    model_ids: list[int] = Field(default_factory=list)
    build_id: int | None = None
    devices: list[str] = Field(default_factory=list)
    space: dict[str, Any] = Field(default_factory=dict)
    strategy: dict[str, Any] = Field(default_factory=dict)
    objectives: list[Any] = Field(default_factory=list)
    constraints: list[Any] = Field(default_factory=list)
    modules: list[str] = Field(default_factory=list)
    repetitions: int = 1
    allow_igpu: bool = False
    n_prompt: int | None = None  # bench -p default for every trial; None = runner fallback
    n_gen: int | None = None     # bench -n default for every trial; None = runner fallback


class ExperimentPatch(BaseModel):
    name: str | None = None
    description: str | None = None
    model_ids: list[int] | None = None
    build_id: int | None = None
    devices: list[str] | None = None
    space: dict[str, Any] | None = None
    strategy: dict[str, Any] | None = None
    objectives: list[Any] | None = None
    constraints: list[Any] | None = None
    modules: list[str] | None = None
    repetitions: int | None = None
    allow_igpu: bool | None = None
    n_prompt: int | None = None
    n_gen: int | None = None


class EstimateIn(BaseModel):
    """Pre-create review body: the builder's review step before the
    experiment exists (same fields as ExperimentIn, minus name)."""
    model_ids: list[int] = Field(default_factory=list)
    build_id: int | None = None
    devices: list[str] = Field(default_factory=list)
    space: dict[str, Any] = Field(default_factory=dict)
    strategy: dict[str, Any] = Field(default_factory=dict)
    modules: list[str] = Field(default_factory=list)
    repetitions: int = 1
    allow_igpu: bool = False


def _check_build(request: Request, build_id: int | None) -> None:
    if build_id is None:
        return
    conn = connect(request.app.state.db_path)
    try:
        if get_build(conn, build_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown build_id {build_id}")
    finally:
        conn.close()


@router.get("/experiments")
def get_experiments(request: Request) -> dict:
    conn = connect(request.app.state.db_path)
    try:
        return {"experiments": list_experiments(conn)}
    finally:
        conn.close()


@router.post("/experiments")
def create_experiment(request: Request, body: ExperimentIn) -> dict:
    _check_build(request, body.build_id)
    try:
        validate_staging(body.modules or [], body.constraints or [])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    conn = connect(request.app.state.db_path)
    try:
        experiment_id = insert_experiment(conn, body.model_dump())
        return {"experiment": get_experiment(conn, experiment_id)}
    finally:
        conn.close()


@router.patch("/experiments/{experiment_id}")
def patch_experiment(request: Request, experiment_id: int, body: ExperimentPatch) -> dict:
    _check_build(request, body.build_id)
    fields = body.model_dump(exclude_unset=True)
    if not fields:
        raise HTTPException(status_code=400, detail="no fields to update")
    conn = connect(request.app.state.db_path)
    try:
        current = get_experiment(conn, experiment_id)
        if current is None:
            raise HTTPException(status_code=404, detail=f"unknown experiment id {experiment_id}")
        # Validate the merged view: a partial patch still has to leave the
        # experiment staggable (module order + constraint metrics, SPEC §7.4).
        try:
            validate_staging(fields.get("modules", current.get("modules") or []),
                             fields.get("constraints", current.get("constraints") or []))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        experiment = update_experiment(conn, experiment_id, fields)
        if experiment is None:
            raise HTTPException(status_code=404, detail=f"unknown experiment id {experiment_id}")
        return {"experiment": experiment}
    finally:
        conn.close()


# ---------------------------------------------------------------- simple mode

class SimpleIn(BaseModel):
    question: Literal["new", "current"] = "new"
    model_id: int | None = None  # "new": the scanned model
    entry: str | None = None  # "current": the llama-swap entry
    n_ctx: int | None = None
    quick: bool = False
    cache_quality: str = "q8_0"
    vram_limit_mb: int | None = Field(default=None, gt=0)  # the most it may use
    vram_min_mb: int | None = Field(default=None, gt=0)  # "new": the least it should use


@router.post("/experiments/simple")
def create_and_start_simple(request: Request, body: SimpleIn) -> dict:
    """Simple mode's Start button: build the
    ``simple`` experiment from the choice and start its search. 400 with the
    reason when the choice cannot be measured."""
    queue = _queue(request)
    config = request.app.state.config
    conn = connect(request.app.state.db_path)
    try:
        experiment_id = simple.create(
            conn, config, simple.prepare(conn, config, **body.model_dump()))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        conn.close()
    queue.enqueue_simple(experiment_id)
    return {"experiment_id": experiment_id}


# ---------------------------------------------------------------- M2 bridge

class StartIn(BaseModel):
    configs: list[dict[str, Any]] = Field(default_factory=list)


def _queue(request: Request):
    queue = getattr(request.app.state, "queue", None)
    if queue is None:
        raise HTTPException(status_code=503, detail="queue not available")
    return queue


def _require_experiment(request: Request, experiment_id: int) -> dict:
    conn = connect(request.app.state.db_path)
    try:
        experiment = get_experiment(conn, experiment_id)
        if experiment is None:
            raise HTTPException(status_code=404, detail=f"unknown experiment id {experiment_id}")
        return experiment
    finally:
        conn.close()


@router.post("/experiments/{experiment_id}/start")
def start_experiment(request: Request, experiment_id: int,
                     body: StartIn | None = None) -> dict:
    """Start bridge: an explicit ``configs`` body queues one trial per config
    (M2 bridge); an empty body with a non-empty space expands it through the
    grid/random strategy; an empty body with an empty space queues one default
    trial (M2 behavior kept). M5: a ``bayesian`` strategy starts through the
    queue's ask-tell path instead — any ``configs`` body is ignored (the study
    drives the trials). A ``simple`` strategy does the same through
    ``enqueue_simple``."""
    queue = _queue(request)
    experiment = _require_experiment(request, experiment_id)
    if not experiment.get("build_id"):
        raise HTTPException(status_code=400, detail="experiment has no build_id")
    if not experiment.get("model_ids"):
        raise HTTPException(status_code=400, detail="experiment has no model_ids")
    kind = (experiment.get("strategy") or {}).get("type")
    if kind in ("bayesian", "simple"):
        enqueue = queue.enqueue_bayesian if kind == "bayesian" else queue.enqueue_simple
        try:
            result = enqueue(experiment_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        conn = connect(request.app.state.db_path)
        try:
            return {**result, "experiment": get_experiment(conn, experiment_id)}
        finally:
            conn.close()
    configs = (body.configs if body else []) or []
    if not configs:
        space = experiment.get("space") or {}
        if space:
            try:
                configs = build_configs(space, experiment.get("strategy") or {})
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            configs = [{}]
    result = queue.enqueue_experiment_configs(experiment_id, configs)
    conn = connect(request.app.state.db_path)
    try:
        return {**result, "experiment": get_experiment(conn, experiment_id)}
    finally:
        conn.close()


@router.post("/experiments/{experiment_id}/pause")
def pause_experiment(request: Request, experiment_id: int) -> dict:
    """M2 queue is global (one GPU worker): experiment pause pauses the queue
    (current trial finishes, then no new dequeues — A11)."""
    _require_experiment(request, experiment_id)
    _queue(request).pause()
    return _queue(request).state_dict()


@router.post("/experiments/{experiment_id}/resume")
def resume_experiment(request: Request, experiment_id: int) -> dict:
    """M4 resume, extended: re-queue this experiment's cancelled trials and
    failed trials with a retryable reason (taxonomy.RETRYABLE_FAILURE_REASONS:
    app_restart, precondition_failed; completed configs skipped by
    config_hash), then the global queue resume (clears pause/halt)."""
    _require_experiment(request, experiment_id)
    queue = _queue(request)
    try:
        result = queue.resume_experiment(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {**result, "queue": queue.state_dict()}


@router.post("/experiments/{experiment_id}/cancel")
def cancel_experiment(request: Request, experiment_id: int) -> dict:
    _require_experiment(request, experiment_id)
    try:
        return _queue(request).cancel_experiment(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _delete_optuna_study(config: Config, experiment_id: int) -> None:
    """Drop the experiment's Optuna study when one exists (bayesian runs).
    A missing study raises KeyError, which simply means nothing to clean."""
    db_path = Path(config.data_dir) / "optuna.db"
    if not db_path.is_file():
        return
    try:
        optuna.delete_study(study_name=study_name(experiment_id),
                            storage=f"sqlite:///{db_path}")
    except KeyError:
        pass


@router.delete("/experiments/{experiment_id}")
def delete_experiment(request: Request, experiment_id: int) -> dict:
    """Delete an experiment with its trials, measurements and resource samples
    (newest-first so rerun self-references stay valid) and drop its Optuna
    study when one exists. 409 while any trial is still active."""
    _require_experiment(request, experiment_id)
    conn = connect(request.app.state.db_path)
    try:
        if count_active_trials(conn, experiment_id):
            raise HTTPException(
                status_code=409,
                detail=f"experiment {experiment_id} has active trials; cancel them first",
            )
        delete_experiment_cascade(conn, experiment_id)
    finally:
        conn.close()
    _delete_optuna_study(request.app.state.config, experiment_id)
    return {"deleted": experiment_id}


# ---------------------------------------------------------------- M4 review/presets

def _review(request: Request, *, build_id: int | None, model_ids: list[int],
            devices: list[str], space: dict[str, Any], strategy: dict[str, Any],
            modules: list[str], repetitions: int, allow_igpu: bool) -> dict:
    app_config = request.app.state.config
    conn = connect(request.app.state.db_path)
    try:
        return experiments_service.review_configs(
            conn, app_config, build_id=build_id, model_ids=model_ids,
            devices=devices, space=space, strategy=strategy, modules=modules,
            repetitions=repetitions, allow_igpu=allow_igpu,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        conn.close()


@router.get("/experiments/{experiment_id}/estimate")
def estimate_experiment(request: Request, experiment_id: int) -> dict:
    """Review step for an existing experiment: expanded trial count, validity
    filtering, placement estimates against budgets, heuristic time estimate."""
    experiment = _require_experiment(request, experiment_id)
    return _review(
        request,
        build_id=experiment.get("build_id"),
        model_ids=experiment.get("model_ids") or [],
        devices=experiment.get("devices") or [],
        space=experiment.get("space") or {},
        strategy=experiment.get("strategy") or {},
        modules=experiment.get("modules") or [],
        repetitions=int(experiment.get("repetitions") or 1),
        allow_igpu=bool(experiment.get("allow_igpu")),
    )


@router.post("/experiments/estimate")
def estimate_before_create(request: Request, body: EstimateIn) -> dict:
    """Pre-create review (the builder's review step): same payload as
    GET /api/experiments/{id}/estimate for a definition that does not exist
    yet. Nothing is persisted."""
    return _review(
        request,
        build_id=body.build_id,
        model_ids=body.model_ids,
        devices=body.devices,
        space=body.space,
        strategy=body.strategy,
        modules=body.modules,
        repetitions=body.repetitions,
        allow_igpu=body.allow_igpu,
    )


@router.get("/presets")
def get_presets() -> dict:
    """Starter presets ship as data (package ``presets/`` dir), not hardcoded."""
    return {"presets": list_presets()}


# ---------------------------------------------------------------- M5 re-measure

class RemeasureIn(BaseModel):
    k: int = Field(ge=1)
    repetitions: int = Field(ge=1)


def _insert_rerun(conn, experiment: dict[str, Any], trial: dict[str, Any],
                  repetitions: int) -> int:
    """One re-measure trial: same config with a ``repetitions`` override,
    ``rerun_of_trial_id`` set, config_hash recomputed (the config changed),
    dedupe bypassed (direct insert). device/modules are kept out of the hash
    exactly like the enqueue path computes it."""
    config = dict(trial.get("config") or {})
    modules = config.pop("modules", None) or experiment.get("modules") or ["throughput"]
    device = config.pop("device", None)
    config["repetitions"] = repetitions
    model = get_model(conn, trial["model_id"]) if trial.get("model_id") else None
    config_hash = gate.config_hash(model, experiment.get("build_id"),
                                   config, modules)
    return insert_trial(conn, {
        "experiment_id": int(experiment["id"]),
        "model_id": trial.get("model_id"),
        "config": {**config, "device": device, "modules": modules},
        "config_hash": config_hash,
        "rerun_of_trial_id": int(trial["id"]),
        "placement": trial.get("placement"),
    })


@router.post("/experiments/{experiment_id}/remeasure-top-k")
def remeasure_top_k(request: Request, experiment_id: int, body: RemeasureIn) -> dict:
    """Re-measure the top-K configs with the given repetitions (plan-m5 A9):
    rank completed trials (lbl.ranking.rank_trials), insert one new trial per
    top-K entry and wake the queue. Works for any strategy; bayesian trials
    included (they are ordinary trials once completed)."""
    experiment = _require_experiment(request, experiment_id)
    queue = _queue(request)  # 503 before any insert when the queue is absent
    conn = connect(request.app.state.db_path)
    try:
        trials_by_id = {int(t["id"]): t
                        for t in list_trials(conn, experiment_id=experiment_id)}
        ranked = rank_trials(conn, experiment)
        new_trial_ids = [
            _insert_rerun(conn, experiment, trials_by_id[entry["trial_id"]],
                          body.repetitions)
            for entry in ranked[: body.k]
        ]
    finally:
        conn.close()
    queue.notify()
    return {"experiment_id": experiment_id, "k": body.k,
            "repetitions": body.repetitions, "new_trial_ids": new_trial_ids,
            "ranked": ranked}