"""Trial endpoints (SPEC §9.1, plan-m2 #9 + plan-m4 #7): list/detail/log-tail/
cancel plus measurements and resource samples for the trial page, the explicit
rerun (``rerun_of_trial_id``) and the best-config export (shell/json/env).

The log tail reads the combined trial log under the artifacts dir (deterministic
path, no DB column); the truncation marker is reported so the UI can show it
(A12: cap truncates with a marker).
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from ..db import connect
from ..db.repo import (
    artifacts_log_path,
    get_trial,
    list_measurements,
    list_resource_samples,
    list_trials,
)
from ..services.export import export_for_trial, extension_for

router = APIRouter()

TRUNCATION_NEEDLE = "[lbl: output truncated"


def _queue(request: Request):
    queue = getattr(request.app.state, "queue", None)
    if queue is None:
        raise HTTPException(status_code=503, detail="queue not available")
    return queue


@router.get("/trials")
def get_trials(request: Request, experiment_id: int | None = None,
               status: str | None = None, limit: int = 500) -> dict:
    conn = connect(request.app.state.db_path)
    try:
        return {"trials": list_trials(conn, experiment_id=experiment_id,
                                      status=status, limit=limit)}
    finally:
        conn.close()


@router.get("/trials/{trial_id}")
def get_trial_detail(request: Request, trial_id: int) -> dict:
    conn = connect(request.app.state.db_path)
    try:
        trial = get_trial(conn, trial_id)
        if trial is None:
            raise HTTPException(status_code=404, detail=f"unknown trial id {trial_id}")
        return {
            "trial": trial,
            "measurements": list_measurements(conn, trial_id),
            "resource_samples": list_resource_samples(conn, trial_id, limit=100),
        }
    finally:
        conn.close()


@router.get("/trials/{trial_id}/log")
def get_trial_log(request: Request, trial_id: int, tail_lines: int = 200) -> dict:
    config = request.app.state.config
    conn = connect(request.app.state.db_path)
    try:
        if get_trial(conn, trial_id) is None:
            raise HTTPException(status_code=404, detail=f"unknown trial id {trial_id}")
    finally:
        conn.close()
    path = artifacts_log_path(config.data_dir, trial_id)
    if not path.is_file():
        return {"trial_id": trial_id, "path": str(path), "lines": [],
                "total_lines": 0, "truncated": False}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return {
        "trial_id": trial_id,
        "path": str(path),
        "lines": lines[-tail_lines:],
        "total_lines": len(lines),
        "truncated": any(TRUNCATION_NEEDLE in line for line in lines),
    }


@router.post("/trials/{trial_id}/cancel")
def cancel_trial(request: Request, trial_id: int) -> dict:
    try:
        return _queue(request).cancel_trial(trial_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/trials/{trial_id}/rerun")
def rerun_trial(request: Request, trial_id: int) -> dict:
    """Explicit rerun (SPEC §5.4/§7.3): a NEW trial with rerun_of_trial_id,
    same config_hash, bypassing the completed-config dedupe."""
    try:
        return _queue(request).rerun_trial(trial_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/trials/{trial_id}/export")
def export_trial_endpoint(request: Request, trial_id: int, format: str = "shell") -> Response:
    """Best-config export (SPEC §7.5): shell|json|env through the adapter code
    path; comments carry build commit, measured values and the trial id. The
    M5 alias ``GET /api/export/{id}?format=cmd`` maps to the same service."""
    conn = connect(request.app.state.db_path)
    try:
        payload = export_for_trial(conn, trial_id, format)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        conn.close()
    media_type = ("application/json" if payload["format"] == "json" else "text/plain")
    return Response(content=payload["content"], media_type=media_type,
                    headers={"Content-Disposition":
                             f'attachment; filename="trial-{trial_id}'
                             f'.{extension_for(payload["format"])}"'})