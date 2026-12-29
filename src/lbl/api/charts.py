"""Chart data endpoints (SPEC §9.3, plan-m4 deliverable 6 + plan-m5):
library-neutral JSON rendered by the vendored Plotly in the UI.

Shapes: ``{title, x:{label,unit,scale}, y:{label,unit,scale}, series:[{name,
points:[{x,y,err_lo,err_hi,meta}], style_hint}]}``; heatmap adds
``{x_values, y_values, z}`` with ``z[y_idx][x_idx]``; scatter/Pareto points
carry ``pareto: bool`` in meta. Missing values are explicit ``null`` and gaps
are drawn, never interpolated over. M5 adds optimization-history (x = optuna
trial number, series per objective + best-so-far), param-importance (eta-squared
heuristic, documented) and pareto (2D scatter of the first two objectives).
All endpoints are DB-only — the Optuna study is never loaded for charts."""

from __future__ import annotations

import statistics
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from ..benchmarks import metric_value
from ..db import connect
from ..db.repo import (
    RESOURCE_SAMPLE_CAP,
    get_experiment,
    get_trial,
    list_measurements,
    list_resource_samples,
    list_trials,
)

router = APIRouter()

# Resource-timeline series: one per numeric telemetry column (SPEC §9.3:
# series per column, explicit nulls, no interpolation).
_TIMELINE_COLUMNS = ("vram_used_mb", "vram_free_mb", "ram_available_mb",
                     "child_rss_mb", "child_swap_mb", "gpu_util_pct",
                     "gpu_clock_mhz", "mem_clock_mhz", "power_w",
                     "temp_edge_c", "temp_junction_c", "fan_rpm")

# Config keys never treated as chart axes (runner-injected, not sweep axes).
_AXIS_EXCLUDE = ("device", "modules")


def _axis(label: str, unit: str, scale: str = "linear") -> dict[str, str]:
    return {"label": label, "unit": unit, "scale": scale}


def _mean_or_none(rows: list[dict[str, Any]]) -> float | None:
    means = [r["mean"] for r in rows if r.get("mean") is not None]
    return statistics.fmean(means) if means else None


def _sort_values(values: list[Any]) -> list[Any]:
    """Sorted unique axis values; mixed types fall back to type-tagged order."""
    unique = set(values)
    try:
        return sorted(unique)
    except TypeError:
        return sorted(unique, key=lambda v: (v is None, str(type(v)), repr(v)))


def _trials_with_measurements(conn, experiment_id: int, metric: str
                              ) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    out = []
    for trial in list_trials(conn, experiment_id=experiment_id):
        rows = [m for m in list_measurements(conn, int(trial["id"]))
                if m["metric"] == metric]
        if rows:
            out.append((trial, rows))
    return out


@router.get("/charts/depth-curve")
def depth_curve(request: Request, experiment_id: int, metric: str) -> dict:
    """One series per trial: x = context_depth, y = mean, err = ∓stddev when
    n > 1 else null (never fabricated)."""
    conn = connect(request.app.state.db_path)
    try:
        trials = list_trials(conn, experiment_id=experiment_id)
        series = []
        for trial in trials:
            rows = [m for m in list_measurements(conn, int(trial["id"]))
                    if m["metric"] == metric and m.get("context_depth") is not None]
            points = []
            for row in sorted(rows, key=lambda r: r["context_depth"]):
                mean = row.get("mean")
                spread = row.get("stddev") if (row.get("n") or 0) > 1 else None
                points.append({
                    "x": row["context_depth"],
                    "y": mean,
                    "err_lo": mean - spread if mean is not None and spread is not None else None,
                    "err_hi": mean + spread if mean is not None and spread is not None else None,
                    "meta": {"trial_id": int(trial["id"])},
                })
            series.append({"name": f"trial {trial['id']}", "points": points,
                           "style_hint": None})
        return {
            "title": f"{metric} vs context depth",
            "x": _axis("context_depth", "tokens"),
            "y": _axis(metric, ""),
            "series": series,
        }
    finally:
        conn.close()


def _detect_axes(trials: list[dict[str, Any]], x_param: str | None,
                 y_param: str | None) -> tuple[str, str]:
    """Config keys that vary across the experiment's trials, in sorted order;
    explicit params win. Raises 400 when fewer than two vary."""
    varying: list[str] = []
    keys = sorted({key for trial in trials
                   for key in (trial.get("config") or {})
                   if key not in _AXIS_EXCLUDE})
    for key in keys:
        values = {(trial.get("config") or {}).get(key) for trial in trials}
        if len(values) > 1:
            varying.append(key)
    if x_param and y_param:
        return x_param, y_param
    if len(varying) < 2:
        raise HTTPException(
            status_code=400,
            detail=f"need two varying config keys for heatmap axes "
                   f"(varying: {varying}); pass x_param/y_param explicitly",
        )
    x = x_param or varying[0]
    y = y_param or varying[1]
    return x, y


@router.get("/charts/heatmap")
def heatmap(request: Request, experiment_id: int, metric: str,
            x_param: str | None = None, y_param: str | None = None) -> dict:
    """``{title, x, y, x_values, y_values, z}`` with ``z[y_idx][x_idx]``;
    cells without trials of that metric are explicit ``null``."""
    conn = connect(request.app.state.db_path)
    try:
        trials = list_trials(conn, experiment_id=experiment_id)
        if not trials:
            raise HTTPException(status_code=404,
                                detail=f"experiment {experiment_id} has no trials")
        x_param, y_param = _detect_axes(trials, x_param, y_param)
        # Axes span every trial; cells only carry trials that measured the
        # metric, so unmeasured combos stay explicit null in z.
        x_values = _sort_values([(t.get("config") or {}).get(x_param) for t in trials])
        y_values = _sort_values([(t.get("config") or {}).get(y_param) for t in trials])
        cells: dict[tuple[Any, Any], float | None] = {}
        for trial, rows in _trials_with_measurements(conn, experiment_id, metric):
            config = trial.get("config") or {}
            cells[(config.get(x_param), config.get(y_param))] = _mean_or_none(rows)
        # z[y_idx][x_idx]: look up by (x_value, y_value), matching the key order.
        z = [[cells.get((xv, yv)) for xv in x_values] for yv in y_values]
        return {
            "title": f"{metric} heatmap ({y_param} x {x_param})",
            "x": _axis(x_param, ""),
            "y": _axis(y_param, ""),
            "x_values": x_values,
            "y_values": y_values,
            "z": z,
        }
    finally:
        conn.close()


@router.get("/charts/compare-bars")
def compare_bars(request: Request, trial_ids: str, metric: str) -> dict:
    """One bar per trial: x = trial_id, y = mean of its rows for the metric."""
    ids = [int(part) for part in trial_ids.split(",") if part.strip()]
    if not ids:
        raise HTTPException(status_code=400, detail="trial_ids must be non-empty")
    conn = connect(request.app.state.db_path)
    try:
        points = []
        for trial_id in ids:
            trial = get_trial(conn, trial_id)
            if trial is None:
                raise HTTPException(status_code=404,
                                    detail=f"unknown trial id {trial_id}")
            rows = [m for m in list_measurements(conn, trial_id)
                    if m["metric"] == metric]
            config = trial.get("config") or {}
            points.append({
                "x": trial_id,
                "y": _mean_or_none(rows),
                "err_lo": None,
                "err_hi": None,
                "meta": {"device": config.get("device"),
                         "n_rows": len(rows)},
            })
        return {
            "title": f"{metric} by trial",
            "x": _axis("trial_id", "", "category"),
            "y": _axis(metric, ""),
            "series": [{"name": metric, "points": points, "style_hint": None}],
        }
    finally:
        conn.close()


@router.get("/charts/resource-timeline")
def resource_timeline(request: Request, trial_id: int) -> dict:
    """One series per telemetry column: x = t_offset seconds, y = value or
    explicit ``null`` (gaps drawn, never interpolated)."""
    conn = connect(request.app.state.db_path)
    try:
        trial = get_trial(conn, trial_id)
        if trial is None:
            raise HTTPException(status_code=404, detail=f"unknown trial id {trial_id}")
        # Repo returns latest-first; the chart needs chronological order.
        samples = sorted(list_resource_samples(conn, trial_id, limit=RESOURCE_SAMPLE_CAP),
                         key=lambda s: s.get("t_offset_ms") or 0)
        series = []
        for column in _TIMELINE_COLUMNS:
            points = [{
                "x": (s.get("t_offset_ms") or 0) / 1000.0,
                "y": s.get(column),  # None -> explicit null, no interpolation
                "err_lo": None,
                "err_hi": None,
                "meta": {"phase": s.get("phase")},
            } for s in samples]
            series.append({"name": column, "points": points, "style_hint": None})
        return {
            "title": f"resource timeline — trial {trial_id}",
            "x": _axis("t", "s"),
            "y": _axis("value", "mixed"),
            "series": series,
        }
    finally:
        conn.close()


# ---------------------------------------------------------------- M5 charts

def _require_experiment_or_404(conn, experiment_id: int) -> dict[str, Any]:
    experiment = get_experiment(conn, experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404,
                            detail=f"unknown experiment id {experiment_id}")
    return experiment


@router.get("/charts/optimization-history")
def optimization_history(request: Request, experiment_id: int) -> dict:
    """x = optuna trial number, one series per objective plus a best-so-far
    series per objective (SPEC §9.3). Trials without an optuna number
    (non-bayesian) are not on this axis; failed/missing objective values are
    explicit ``null``; best-so-far carries the last known best forward."""
    conn = connect(request.app.state.db_path)
    try:
        experiment = _require_experiment_or_404(conn, experiment_id)
        objectives = experiment.get("objectives") or []
        trials = [t for t in list_trials(conn, experiment_id=experiment_id)
                  if t.get("optuna_trial_number") is not None]
        series: list[dict[str, Any]] = []
        for obj in objectives:
            metric = obj.get("metric")
            direction = obj.get("direction", "maximize")
            value_points: list[dict[str, Any]] = []
            best_points: list[dict[str, Any]] = []
            best: float | None = None
            for trial in sorted(trials, key=lambda t: int(t["optuna_trial_number"])):
                value = metric_value(list_measurements(conn, int(trial["id"])), metric)
                if value is not None:
                    if best is None or (value > best if direction == "maximize"
                                        else value < best):
                        best = value
                value_points.append({
                    "x": int(trial["optuna_trial_number"]), "y": value,
                    "err_lo": None, "err_hi": None,
                    "meta": {"trial_id": int(trial["id"]), "status": trial["status"]},
                })
                best_points.append({
                    "x": int(trial["optuna_trial_number"]), "y": best,
                    "err_lo": None, "err_hi": None,
                    "meta": {"trial_id": int(trial["id"])},
                })
            series.append({"name": metric, "points": value_points, "style_hint": None})
            series.append({"name": f"best {metric}", "points": best_points,
                           "style_hint": "step"})
        return {
            "title": "optimization history",
            "x": _axis("optuna trial", "", "linear"),
            "y": _axis("objective value", "", "linear"),
            "series": series,
        }
    finally:
        conn.close()


def _eta_squared(groups: dict[Any, list[float]]) -> float:
    """SS_between / SS_total over the param's value groups (documented M5
    heuristic). 0 when the param has one group or the objective does not
    vary — a param that cannot explain anything scores zero, never null."""
    all_values = [v for values in groups.values() for v in values]
    if len(groups) < 2 or not all_values:
        return 0.0
    grand = statistics.fmean(all_values)
    ss_total = sum((v - grand) ** 2 for v in all_values)
    if ss_total == 0:
        return 0.0
    ss_between = sum(len(values) * (statistics.fmean(values) - grand) ** 2
                     for values in groups.values())
    return ss_between / ss_total


@router.get("/charts/param-importance")
def param_importance(request: Request, experiment_id: int) -> dict:
    """eta-squared of each config param over the objective values of the trials
    that measured it (documented heuristic, plan-m5): one series per objective,
    categorical x-axis (param names), y in [0, 1]. Trials missing the objective
    metric are excluded (explicit-null semantics, never fabricated)."""
    conn = connect(request.app.state.db_path)
    try:
        experiment = _require_experiment_or_404(conn, experiment_id)
        objectives = experiment.get("objectives") or []
        trials = list_trials(conn, experiment_id=experiment_id)
        keys = sorted({key for trial in trials
                       for key in (trial.get("config") or {})
                       if key not in _AXIS_EXCLUDE})
        series: list[dict[str, Any]] = []
        for obj in objectives:
            metric = obj.get("metric")
            groups_by_key: dict[str, dict[Any, list[float]]] = {key: {} for key in keys}
            for trial in trials:
                value = metric_value(list_measurements(conn, int(trial["id"])), metric)
                if value is None:
                    continue  # explicit null: excluded from the heuristic
                config = trial.get("config") or {}
                for key in keys:
                    if key in config:
                        groups_by_key[key].setdefault(config[key], []).append(value)
            points = []
            for key in keys:
                groups = groups_by_key[key]
                points.append({
                    "x": key, "y": _eta_squared(groups),
                    "err_lo": None, "err_hi": None,
                    "meta": {"n_groups": len(groups),
                             "n_trials": sum(len(v) for v in groups.values())},
                })
            series.append({"name": metric, "points": points, "style_hint": None})
        return {
            "title": "parameter importance (eta-squared)",
            "x": _axis("parameter", "", "category"),
            "y": _axis("eta-squared", "", "linear"),
            "series": series,
        }
    finally:
        conn.close()


@router.get("/charts/pareto")
def pareto_chart(request: Request, experiment_id: int) -> dict:
    """2D scatter of the first two objectives (SPEC §9.3): points carry
    ``pareto: bool`` (member of the experiment's stored front). Trials that are
    not completed or miss either objective are not plottable (excluded). 400
    when the experiment has fewer than two objectives."""
    conn = connect(request.app.state.db_path)
    try:
        experiment = _require_experiment_or_404(conn, experiment_id)
        objectives = experiment.get("objectives") or []
        if len(objectives) < 2:
            raise HTTPException(status_code=400,
                                detail="pareto chart needs at least two objectives")
        obj_x, obj_y = objectives[0], objectives[1]
        front = {int(i) for i in (experiment.get("pareto") or [])}
        points: list[dict[str, Any]] = []
        for trial in list_trials(conn, experiment_id=experiment_id):
            if trial["status"] != "completed":
                continue
            vx = metric_value(list_measurements(conn, int(trial["id"])), obj_x.get("metric"))
            vy = metric_value(list_measurements(conn, int(trial["id"])), obj_y.get("metric"))
            if vx is None or vy is None:
                continue  # explicit null: not plottable, never fabricated
            points.append({
                "x": vx, "y": vy, "err_lo": None, "err_hi": None,
                "meta": {"trial_id": int(trial["id"]),
                         "pareto": int(trial["id"]) in front,
                         "status": trial["status"]},
            })
        return {
            "title": f"Pareto front ({obj_x.get('metric')} vs {obj_y.get('metric')})",
            "x": _axis(obj_x.get("metric"), "", "linear"),
            "y": _axis(obj_y.get("metric"), "", "linear"),
            "series": [{"name": "trials", "points": points, "style_hint": "scatter"}],
        }
    finally:
        conn.close()