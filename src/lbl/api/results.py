"""Cross-experiment results endpoints (SPEC §9.1, plan-m5): cursor-paginated
``GET /api/results`` (filters: experiment_id/status/metric; the cursor is the
last returned trial id) and ``GET /api/compare`` (side-by-side metrics for a
list of trial ids). Both are read-only DB views; no runner involvement."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from ..benchmarks import metric_value
from ..db import connect
from ..db.repo import get_trial, list_measurements, list_trials_page

router = APIRouter()

DEFAULT_LIMIT = 50
MAX_LIMIT = 500
MAX_COMPARE_TRIALS = 20


@router.get("/results")
def get_results(request: Request, experiment_id: int | None = None,
                status: str | None = None, metric: str | None = None,
                cursor: str | None = None, limit: int = DEFAULT_LIMIT) -> dict:
    """Cursor pagination: items ordered by trial id ASC, ``?cursor=`` is the
    last returned trial id (string), ``next_cursor`` is null on the last page.
    ``metric`` keeps only trials that measured it (EXISTS on measurements)."""
    limit = max(1, min(int(limit), MAX_LIMIT))
    try:
        after_id = int(cursor) if cursor not in (None, "") else None
    except ValueError:
        raise HTTPException(status_code=400,
                            detail=f"cursor {cursor!r} is not a trial id")
    conn = connect(request.app.state.db_path)
    try:
        # One extra row answers "is there a next page" without a count query.
        rows = list_trials_page(conn, experiment_id=experiment_id, status=status,
                                metric=metric, after_id=after_id, limit=limit + 1)
    finally:
        conn.close()
    items = rows[:limit]
    next_cursor = str(items[-1]["id"]) if len(rows) > limit else None
    return {"items": items, "next_cursor": next_cursor, "count": len(items)}


@router.get("/compare")
def compare_trials(request: Request, trial_ids: str) -> dict:
    """Side-by-side comparison of up to 20 trials: each trial's row + its
    measurements, plus a ``metric -> {trial_id: median}`` matrix (explicit
    nulls for missing metrics, never fabricated). Unknown ids are 404."""
    try:
        ids = [int(part) for part in trial_ids.split(",") if part.strip()]
    except ValueError:
        raise HTTPException(status_code=400,
                            detail=f"trial_ids {trial_ids!r} is not a comma list of ints")
    if not ids:
        raise HTTPException(status_code=400, detail="trial_ids is empty")
    if len(ids) > MAX_COMPARE_TRIALS:
        raise HTTPException(status_code=400,
                            detail=f"too many trial ids (max {MAX_COMPARE_TRIALS})")
    conn = connect(request.app.state.db_path)
    try:
        trials = []
        matrix: dict[str, dict[str, float | None]] = {}
        for trial_id in ids:
            trial = get_trial(conn, trial_id)
            if trial is None:
                raise HTTPException(status_code=404,
                                    detail=f"unknown trial id {trial_id}")
            measurements = list_measurements(conn, trial_id)
            trials.append({"trial": trial, "measurements": measurements})
            for metric in sorted({m["metric"] for m in measurements}):
                matrix.setdefault(metric, {})[str(trial_id)] = \
                    metric_value(measurements, metric)
        # Explicit nulls for every trial a metric has no row for (never omit,
        # never fabricate): the UI draws the gap.
        for values in matrix.values():
            for trial_id in ids:
                values.setdefault(str(trial_id), None)
    finally:
        conn.close()
    return {"trials": trials, "metrics": matrix}