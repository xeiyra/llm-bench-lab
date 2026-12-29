"""Settings endpoints (SPEC §9.2, plan-m2 A13): GET/PUT /api/settings.

The M2 editable runtime setting is ``recovery_hook_command`` (db settings
table; falls back to the config default, which is EMPTY — A13 "empty by
default"). The hook never runs automatically: only POST /api/system/recovery
runs it, on an explicit click, and records the outcome in ``recovery_hook_last``.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict

from ..db import connect
from ..db.repo import list_settings, set_setting

router = APIRouter()

EDITABLE_KEYS = ("recovery_hook_command",)


class SettingsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recovery_hook_command: str | None = None


def effective_recovery_hook(request: Request) -> str:
    """Settings-table override, else the config default (empty unless set)."""
    conn = connect(request.app.state.db_path)
    try:
        stored = list_settings(conn)
    finally:
        conn.close()
    hook = stored.get("recovery_hook_command")
    if hook is None:
        return request.app.state.config.recovery_hook_command
    return str(hook)


@router.get("/settings")
def get_settings(request: Request) -> dict:
    conn = connect(request.app.state.db_path)
    try:
        stored = list_settings(conn)
    finally:
        conn.close()
    return {
        "settings": stored,
        "recovery_hook_command": effective_recovery_hook(request),
        "config": request.app.state.config.public_summary(),
    }


@router.put("/settings")
def put_settings(request: Request, body: SettingsPatch) -> dict:
    fields = body.model_dump(exclude_unset=True)
    conn = connect(request.app.state.db_path)
    try:
        for key, value in fields.items():
            if key in EDITABLE_KEYS:
                set_setting(conn, key, value)
        return {"settings": list_settings(conn)}
    finally:
        conn.close()