"""Machine endpoints (SPEC §9.1): GET/POST /api/machines.

POST captures the current machine (read-only /proc, /sys, lspci — SPEC 0.4).
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..db import connect
from ..db.repo import insert_machine, list_machines
from ..services.machine import detect_machine

router = APIRouter()


@router.get("/machines")
def get_machines(request: Request) -> dict:
    conn = connect(request.app.state.db_path)
    try:
        return {"machines": list_machines(conn)}
    finally:
        conn.close()


@router.post("/machines")
def create_machine(request: Request) -> dict:
    row = detect_machine(request.app.state.config.sysfs_root)
    conn = connect(request.app.state.db_path)
    try:
        machine_id = insert_machine(conn, row)
    finally:
        conn.close()
    return {"machine": {**row, "id": machine_id}}