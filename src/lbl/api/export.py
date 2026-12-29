"""Best-config export alias (SPEC §7.5, plan-m5): ``GET /api/export/{trial_id}
?format=cmd|json|env``. ``cmd`` maps to the shell format (the same service code
path as ``GET /api/trials/{id}/export``); csv and md are Phase-2 pending and
answer 400 until they exist."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from ..db import connect
from ..services.export import export_for_trial, extension_for

router = APIRouter()

# M5 format alias -> service format; csv/md are pending (Phase 2).
EXPORT_ALIASES = {"cmd": "shell", "json": "json", "env": "env"}
PENDING_FORMATS = ("csv", "md")


@router.get("/export/{trial_id}")
def export_trial_alias(request: Request, trial_id: int, format: str = "cmd") -> Response:
    """Alias of the M4 export route with the ``cmd`` name; identical payload."""
    if format in PENDING_FORMATS:
        raise HTTPException(status_code=400,
                            detail=f"format {format!r} is not available yet")
    fmt = EXPORT_ALIASES.get(format)
    if fmt is None:
        raise HTTPException(status_code=400,
                            detail=f"unknown format {format!r} (expected cmd|json|env)")
    conn = connect(request.app.state.db_path)
    try:
        payload = export_for_trial(conn, trial_id, fmt)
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