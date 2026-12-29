"""Build endpoints (SPEC §9.1): GET/POST /api/builds + POST /api/builds/detect.

Detection runs only the allowed read-only invocations (``--version``/``--help``/
``--list-devices``, 30 s timeout each, SPEC 0.4 — no model is loaded) and
captures the machine alongside the build rows. Detect replaces the recorded
builds under the scanned engines dir with what it finds: stale rows are
pruned, except builds still referenced by an experiment (kept so their
``experiments.build_id`` FK stays valid) and rows registered outside the scan
scope."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ..db import connect
from ..db.repo import (
    get_build,
    insert_machine,
    latest_machine,
    list_builds,
    prune_stale_builds,
    upsert_build,
)
from ..services import machine as machine_service
from ..services.builds import build_row, detect_builds

router = APIRouter()


class BuildIn(BaseModel):
    root_dir: str


class DetectIn(BaseModel):
    engines_dir: str | None = None


@router.get("/builds")
def get_builds(request: Request) -> dict:
    conn = connect(request.app.state.db_path)
    try:
        return {"builds": list_builds(conn)}
    finally:
        conn.close()


@router.post("/builds")
def create_build(request: Request, body: BuildIn) -> dict:
    root = Path(body.root_dir)
    if not root.is_dir():
        raise HTTPException(status_code=400, detail=f"not a directory: {root}")
    row = build_row(root)
    if row is None:
        raise HTTPException(
            status_code=400,
            detail=f"no llama-server binary under {root} (bin/ or flat layout)",
        )
    conn = connect(request.app.state.db_path)
    try:
        latest = latest_machine(conn)
        build_id = upsert_build(conn, {**row, "machine_id": latest["id"] if latest else None})
        return {"build": get_build(conn, build_id)}
    finally:
        conn.close()


@router.post("/builds/detect")
def detect(request: Request, body: DetectIn | None = None) -> dict:
    config = request.app.state.config
    engines_dir = Path(body.engines_dir) if body and body.engines_dir else config.engines_dir
    if not engines_dir.is_dir():
        raise HTTPException(status_code=400, detail=f"engines dir not found: {engines_dir}")
    rows = detect_builds(engines_dir)
    conn = connect(request.app.state.db_path)
    try:
        captured = machine_service.detect_machine(config.sysfs_root)
        machine_id = insert_machine(conn, captured)
        builds = []
        for row in rows:
            build_id = upsert_build(conn, {**row, "machine_id": machine_id})
            builds.append(get_build(conn, build_id))
        pruned, kept = prune_stale_builds(
            conn, engines_dir, {row["label"] for row in rows})
    finally:
        conn.close()
    return {"builds": builds, "count": len(builds), "machine_id": machine_id,
            "pruned": pruned, "kept_referenced": kept}