"""System endpoints (SPEC §9.2). M0: read-only machine status; M2 extends it
with the GPU lock holder, machine state, recovery flag and the precondition
banner, plus the explicit-click recovery hook (never automatic — A13).
"""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess

from fastapi import APIRouter, HTTPException, Request

from ..db import connect, get_user_version
from ..db.repo import get_setting, latest_precondition_banner, set_setting
from ..runner.base import utcnow
from ..services.machine import read_meminfo

router = APIRouter()

RECOVERY_TIMEOUT_S = 300


@router.get("/system/status")
def system_status(request: Request) -> dict:
    config = request.app.state.config
    mem = read_meminfo()
    conn = connect(request.app.state.db_path)
    try:
        schema_version = get_user_version(conn)
        needs_recovery = bool(get_setting(conn, "needs_recovery"))
        banner = latest_precondition_banner(conn)
    finally:
        conn.close()
    queue = getattr(request.app.state, "queue", None)
    return {
        "hostname": socket.gethostname(),
        "cpu_cores": os.cpu_count(),
        "mem": {
            "total_kb": mem.get("MemTotal"),
            "available_kb": mem.get("MemAvailable"),
            "swap_total_kb": mem.get("SwapTotal"),
            "swap_free_kb": mem.get("SwapFree"),
        },
        "schema_version": schema_version,
        "config": config.public_summary(),
        "queue": queue.state_dict() if queue is not None else None,
        "machine_state": "needs_recovery" if needs_recovery else "ok",
        "needs_recovery": needs_recovery,
        "precondition_banner": banner,
    }


@router.post("/system/recovery")
async def run_recovery(request: Request) -> dict:
    """Run the user-configured recovery hook ONCE on an explicit click (A13).
    Empty command -> not run. Exit 0 clears ``needs_recovery``. The queue stays
    halted until an explicit resume; foreign processes are never touched."""
    conn = connect(request.app.state.db_path)
    try:
        hook = get_setting(conn, "recovery_hook_command")
    finally:
        conn.close()
    if hook is None:
        hook = request.app.state.config.recovery_hook_command
    if not hook:
        return {"ran": False, "detail": "recovery hook command is empty (settings/config)"}
    if getattr(request.app.state, "recovery_running", False):
        raise HTTPException(status_code=409, detail="recovery hook already running")
    request.app.state.recovery_running = True
    try:
        done = await asyncio.to_thread(
            subprocess.run, hook, shell=True, capture_output=True, text=True,
            timeout=RECOVERY_TIMEOUT_S, check=False,
        )
        outcome = {
            "ran_at": utcnow(),
            "command": hook,
            "exit_code": done.returncode,
            "stdout_tail": done.stdout[-2000:],
            "stderr_tail": done.stderr[-2000:],
        }
        conn = connect(request.app.state.db_path)
        try:
            set_setting(conn, "recovery_hook_last", outcome)
            if done.returncode == 0:
                set_setting(conn, "needs_recovery", False)
        finally:
            conn.close()
        return {"ran": True, "outcome": outcome}
    finally:
        request.app.state.recovery_running = False