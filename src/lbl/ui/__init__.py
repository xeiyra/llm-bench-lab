"""Server-rendered UI routes (SPEC §2.3: render-only, no business logic).

Pages render from the service layer / DB and every page action has an API
equivalent. M1: dashboard (machine summary), models, builds, settings.
M2 adds the trial detail page and the dashboard's queue/live-trial/banner
sections (live updates via SSE in the browser; the pages themselves stay
render-only). M4 adds the experiment builder and experiment detail pages
(SPEC §9.4) and the trial page's placement-vs-measured section. M5 adds the
compare page (SPEC §9.4) and the experiment page's Pareto-front badge.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.templating import Jinja2Templates

from ..benchmarks import metric_value
from ..db import connect
from ..db.repo import (
    artifacts_log_path,
    get_experiment,
    get_setting,
    get_trial,
    latest_precondition_banner,
    list_builds,
    list_experiments,
    list_measurements,
    list_models,
    list_resource_samples,
    list_settings,
    list_trials,
)
from ..ranking import rank_trials
from ..services.builds import resolve_default_devices
from ..services.machine import detect_machine
from ..services.presets import list_presets
from ..validity import RULE_SET_VERSION

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def human_bytes(n: int | None) -> str:
    """Binary-unit byte size for display; None -> '—'."""
    if n is None:
        return "—"
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
        if value < 1024:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} PiB"


def count_flags(capabilities: dict[str, dict[str, bool]]) -> int:
    """Number of canonical flags present for one tool."""
    return sum(1 for present in capabilities.values() if present)


def tail_log(config, trial_id: int, lines: int = 200) -> list[str]:
    """Tail of the combined trial log (deterministic artifacts path)."""
    path = artifacts_log_path(config.data_dir, trial_id)
    if not path.is_file():
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]


templates.env.filters["filesize"] = human_bytes
templates.env.filters["count_flags"] = count_flags


@router.get("/ui")
def dashboard(request: Request):
    machine = detect_machine(request.app.state.config.sysfs_root)
    queue = request.app.state.queue
    conn = connect(request.app.state.db_path)
    try:
        experiments = list_experiments(conn)
        trials = list_trials(conn, limit=20, newest_first=True)
        needs_recovery = bool(get_setting(conn, "needs_recovery"))
        banner = latest_precondition_banner(conn)
    finally:
        conn.close()
    # Newest experiment carrying an ask error: the alert banner renders from it
    # on load (not only from a live SSE alert) and clears when that experiment's
    # status leaves paused (resume/start lift the recorded error).
    alert_experiment = next((e for e in reversed(experiments) if e.get("error")), None)
    return templates.TemplateResponse(request, "dashboard.html", {
        "machine": machine,
        "queue": queue.state_dict(),
        "experiments": experiments,
        "trials": trials,
        "needs_recovery": needs_recovery,
        "precondition_banner": banner,
        "alert_experiment": alert_experiment,
    })


@router.get("/ui/trials/{trial_id}")
def trial_page(request: Request, trial_id: int):
    config = request.app.state.config
    conn = connect(request.app.state.db_path)
    try:
        trial = get_trial(conn, trial_id)
        if trial is None:
            raise HTTPException(status_code=404, detail=f"unknown trial id {trial_id}")
        measurements = list_measurements(conn, trial_id)
        samples = list_resource_samples(conn, trial_id, limit=50)
    finally:
        conn.close()
    log_lines = tail_log(config, trial_id)
    # Placement vs measured (display-only, SPEC §9.4): estimate persisted at
    # queue time vs the telemetry extremes of this trial's samples.
    measured_vram_peak = max(
        (s["vram_used_mb"] for s in samples if s.get("vram_used_mb") is not None),
        default=None)
    measured_ram_min = min(
        (s["ram_available_mb"] for s in samples if s.get("ram_available_mb") is not None),
        default=None)
    return templates.TemplateResponse(request, "trial.html", {
        "trial": trial,
        "measurements": measurements,
        "samples": samples,
        "log_lines": log_lines,
        "config_json": json.dumps(trial["config"], indent=2),
        "env_json": json.dumps(trial["env_snapshot"], indent=2),
        "placement": trial.get("placement"),
        "measured_vram_peak_mb": measured_vram_peak,
        "measured_ram_min_mb": measured_ram_min,
    })


@router.get("/ui/models")
def models_page(request: Request):
    conn = connect(request.app.state.db_path)
    try:
        models = list_models(conn)
    finally:
        conn.close()
    return templates.TemplateResponse(request, "models.html", {"models": models})


@router.get("/ui/builds")
def builds_page(request: Request):
    config = request.app.state.config
    conn = connect(request.app.state.db_path)
    try:
        builds = list_builds(conn)
    finally:
        conn.close()
    all_devices: list[dict[str, Any]] = [
        device for build in builds for device in build["devices"]
    ]
    return templates.TemplateResponse(
        request,
        "builds.html",
        {
            "builds": builds,
            "default_devices_resolved": resolve_default_devices(
                config.default_devices, all_devices
            ),
        },
    )


@router.get("/ui/settings")
def settings(request: Request):
    config = request.app.state.config
    conn = connect(request.app.state.db_path)
    try:
        stored = list_settings(conn)
    finally:
        conn.close()
    hook = stored.get("recovery_hook_command")
    if hook is None:
        hook = config.recovery_hook_command
    return templates.TemplateResponse(request, "settings.html", {
        "config": config.public_summary(),
        "recovery_hook_command": hook,
        "recovery_hook_last": stored.get("recovery_hook_last"),
    })


@router.get("/ui/builder")
def builder_page(request: Request, from_experiment: int | None = None):
    """Experiment builder (SPEC §9.4, plan-m4 deliverable 3): model/build/
    device selectors, space form, modules, strategy, review step. Render-only;
    every action posts to the API. ``?from_experiment=N`` pre-fills the form
    from that experiment's config (the experiment page's load-into-builder
    button): 404 when the id is unknown."""
    conn = connect(request.app.state.db_path)
    try:
        models = list_models(conn)
        builds = list_builds(conn)
        prepopulate = None
        if from_experiment is not None:
            experiment = get_experiment(conn, from_experiment)
            if experiment is None:
                raise HTTPException(status_code=404,
                                    detail=f"unknown experiment id {from_experiment}")
            prepopulate = {key: experiment.get(key) for key in (
                "name", "model_ids", "build_id", "devices", "space", "strategy",
                "modules", "repetitions", "allow_igpu", "objectives",
                "constraints", "n_prompt", "n_gen")}
    finally:
        conn.close()
    return templates.TemplateResponse(request, "builder.html", {
        "models": models,
        "builds": builds,
        "presets": list_presets(),
        "prepopulate": prepopulate,
        "rule_set_version": RULE_SET_VERSION,
    })


@router.get("/ui/experiments/{experiment_id}")
def experiment_page(request: Request, experiment_id: int):
    """Experiment detail (SPEC §9.4, plan-m4 deliverable 8): trials table with
    status/config/measurements/placement, heatmap + depth-curve charts via the
    chart API, resume button. M5: multi-objective trials on the stored Pareto
    front carry a badge; optimization-history/param-importance/pareto charts
    live behind the chart API."""
    conn = connect(request.app.state.db_path)
    try:
        experiment = get_experiment(conn, experiment_id)
        if experiment is None:
            raise HTTPException(status_code=404,
                                detail=f"unknown experiment id {experiment_id}")
        trials = list_trials(conn, experiment_id=experiment_id)
        model_paths = {int(m["id"]): m["path"] for m in list_models(conn)}
        rows = []
        for trial in trials:
            measurements = list_measurements(conn, int(trial["id"]))
            samples = list_resource_samples(conn, int(trial["id"]), limit=50)
            vram_peak = max((s["vram_used_mb"] for s in samples
                             if s.get("vram_used_mb") is not None), default=None)
            ram_min = min((s["ram_available_mb"] for s in samples
                           if s.get("ram_available_mb") is not None), default=None)
            rows.append({"trial": trial, "measurements": measurements,
                         "measured_vram_peak_mb": vram_peak,
                         "measured_ram_min_mb": ram_min})
        # Optimal-parameters panel: shared ranking with the remeasure-top-K
        # API (lbl.ranking.rank_trials). Single objective: the best completed
        # trial by objective value, direction-aware. Multi-objective: the
        # stored Pareto front. The per-trial metric map key is "metrics",
        # never "values" (Jinja attribute access would hit dict.values).
        objectives = experiment.get("objectives") or []
        ranked = rank_trials(conn, experiment)
        rows_by_id = {int(r["trial"]["id"]): r for r in rows}
        if not objectives:
            optimal = {"kind": "no-objectives"}
        elif len(objectives) == 1:
            metric = objectives[0].get("metric")
            direction = objectives[0].get("direction", "maximize")
            entry = next((e for e in ranked if e["value"] is not None), None)
            best = None
            if entry is not None:
                best = {"trial_id": entry["trial_id"],
                        "config": rows_by_id[entry["trial_id"]]["trial"]["config"],
                        "value": entry["value"]}
            optimal = {"kind": "single", "metric": metric, "direction": direction,
                       "best": best}
        else:
            optimal = {"kind": "multi", "objectives": objectives,
                       "front": [{"trial_id": e["trial_id"],
                                  "config": rows_by_id[e["trial_id"]]["trial"]["config"],
                                  "metrics": {obj.get("metric"): metric_value(
                                      rows_by_id[e["trial_id"]]["measurements"],
                                      obj.get("metric")) for obj in objectives}}
                                 for e in ranked if e["pareto"]]}
    finally:
        conn.close()
    # Model display names: the model row's path basename (models carry no
    # name column); a deleted model row falls back to the bare id.
    model_names = []
    for mid in experiment.get("model_ids") or []:
        name = (model_paths.get(int(mid)) or "").rstrip("/").rsplit("/", 1)[-1]
        model_names.append(f"{mid} {name}" if name else str(mid))
    return templates.TemplateResponse(request, "experiment.html", {
        "experiment": experiment,
        "rows": rows,
        "pareto_ids": {int(i) for i in (experiment.get("pareto") or [])},
        "optimal": optimal,
        "model_names": model_names,
    })


@router.get("/ui/compare")
def compare_page(request: Request, trial_ids: str = ""):
    """Side-by-side comparison (SPEC §9.4, plan-m5): the selected trials'
    metric matrix (medians, explicit gaps). Render-only; the API equivalent is
    ``GET /api/compare?trial_ids=``."""
    ids: list[int] = []
    for part in trial_ids.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.append(int(part))
        except ValueError:
            raise HTTPException(status_code=400,
                                detail=f"trial_ids {trial_ids!r} is not a comma list of ints")
    ids = ids[:20]
    conn = connect(request.app.state.db_path)
    try:
        trials = []
        for trial_id in ids:
            trial = get_trial(conn, trial_id)
            if trial is None:
                raise HTTPException(status_code=404,
                                    detail=f"unknown trial id {trial_id}")
            trials.append({"trial": trial,
                           "measurements": list_measurements(conn, trial_id)})
    finally:
        conn.close()
    metric_names = sorted({m["metric"] for t in trials for m in t["measurements"]})
    matrix = {
        metric: {str(t["trial"]["id"]): metric_value(t["measurements"], metric)
                 for t in trials}
        for metric in metric_names
    }
    return templates.TemplateResponse(request, "compare.html", {
        "trials": trials, "matrix": matrix, "trial_ids": trial_ids,
    })