"""Model endpoints (SPEC §9.1): GET/POST /api/models, POST /api/models/scan,
POST /api/models/{id}/hash.

Scans read GGUF headers only (never tensor data); provided SHA256SUMS hashes
are recorded at scan time, real sha256 is computed lazily by the hash
endpoint, main file first (plan-m1). No automatic hashing of sidecar tables.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ..db import connect
from ..db.repo import get_model, list_models, set_model_sha256, upsert_model
from ..services.models import resolve_sha256, scan_model_dir, scan_roots

router = APIRouter()


class ModelIn(BaseModel):
    path: str


class ScanIn(BaseModel):
    roots: list[str] | None = None


@router.get("/models")
def get_models(request: Request) -> dict:
    conn = connect(request.app.state.db_path)
    try:
        return {"models": list_models(conn)}
    finally:
        conn.close()


@router.post("/models")
def create_model(request: Request, body: ModelIn) -> dict:
    row = scan_model_dir(body.path)
    if row is None:
        raise HTTPException(
            status_code=400,
            detail=f"no readable GGUF weight shard under {body.path}",
        )
    conn = connect(request.app.state.db_path)
    try:
        model_id = upsert_model(conn, row)
        return {"model": get_model(conn, model_id)}
    finally:
        conn.close()


@router.post("/models/scan")
def scan(request: Request, body: ScanIn | None = None) -> dict:
    config = request.app.state.config
    roots = body.roots if body and body.roots else [str(p) for p in config.model_roots]
    rows = scan_roots(roots)
    conn = connect(request.app.state.db_path)
    try:
        models = []
        for row in rows:
            model_id = upsert_model(conn, row)
            models.append(get_model(conn, model_id))
    finally:
        conn.close()
    return {"models": models, "count": len(models)}


@router.post("/models/{model_id}/hash")
def hash_model(request: Request, model_id: int) -> dict:
    conn = connect(request.app.state.db_path)
    try:
        row = get_model(conn, model_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"unknown model id {model_id}")
        try:
            sha256, source = resolve_sha256(row)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        set_model_sha256(conn, model_id, sha256)
    finally:
        conn.close()
    return {"id": model_id, "sha256": sha256, "source": source}