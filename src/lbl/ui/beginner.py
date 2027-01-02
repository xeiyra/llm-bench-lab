"""Simple mode's pages (SPEC §2.3: render-only, no business logic).

``/`` asks which question to answer, ``/start`` takes the choice for it (a
model or a llama-swap entry, context size, quick or full), ``/results`` shows
the search running and then what to use (plan-simple-mode). Pages
render from the service layer / DB and every action posts to an API. Nothing
here imports the runner.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.templating import Jinja2Templates

from ..db import connect
from ..db.repo import get_experiment, list_builds, list_experiments, list_models
from ..services import simple
from ..services.machine import detect_machine
from ..services.results import duration, results_view, simple_view

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _size(mb: int | None) -> str:
    """MB-scale memory value -> plain '24 GB' display; None -> '—'."""
    if mb is None:
        return "—"
    gb = mb / 1024
    text = f"{gb:.1f}"
    if text.endswith(".0"):
        text = text[:-2]
    return f"{text} GB"


def machine_line(machine: dict[str, Any]) -> str:
    """One plain sentence about the machine; graceful fallback with no GPU."""
    gpu = machine.get("gpu_name")
    if gpu:
        # lspci puts the product name in the last brackets: "Vendor Chip [Name]".
        gpu = re.sub(r"^.*\[(.+)\]$", r"\1", gpu)
        return (f"Your graphics card: {gpu}, {_size(machine.get('vram_mb'))} VRAM, "
                f"{_size(machine.get('ram_mb'))} RAM")
    return f"No GPU detected — you have {_size(machine.get('ram_mb'))} RAM"


def readiness_line(n_builds: int, n_models: int) -> str:
    """Build/model counts in plain language; models gate the wizard."""
    if n_models == 0:
        return "No models yet — add one"
    builds = f"{n_builds} build{'' if n_builds == 1 else 's'} found"
    models = f"{n_models} model{'' if n_models == 1 else 's'}"
    return f"{builds}, {models}"


@router.get("/")
def beginner_home(request: Request):
    """Landing page at ``/``: which question to answer. The second one needs a
    llama-swap config that can be read."""
    config = request.app.state.config
    machine = detect_machine(config.sysfs_root)
    conn = connect(request.app.state.db_path)
    try:
        builds = list_builds(conn)
        n_builds = len(builds)
        n_models = len(list_models(conn))
    finally:
        conn.close()
    # llama.cpp names the card it will use, whatever its maker; sysfs only
    # knows the memory of AMD cards.
    card = simple.measured_card(builds, config)
    if card:
        machine = {**machine, "gpu_name": card.get("description"),
                   "vram_mb": card.get("vram_mb")}
    return templates.TemplateResponse(request, "beginner_home.html", {
        "machine_line": machine_line(machine),
        "readiness": readiness_line(n_builds, n_models),
        "can_improve": simple.llamaswap_models(request.app.state.config) is not None,
    })


def _model_view(model: dict[str, Any]) -> dict[str, Any]:
    """Display fields for one model in the list (render-only formatting)."""
    size = model.get("file_size")
    return {
        "id": int(model["id"]),
        "name": simple.model_name(model),
        "size_label": f"{size / 1073741824:.1f} GB" if size else "—",
    }


def _queue_of(request: Request):
    return getattr(request.app.state, "queue", None)


def _positive(text: str) -> int | None:
    return int(text) if text.isdecimal() and int(text) else None


@router.get("/start")
def beginner_start(request: Request, question: str = "new", model_id: int | None = None,
                   entry: str | None = None, n_ctx: str = "", quick: bool = False,
                   cache_quality: str = "q8_0", vram_limit_mb: str = "",
                   vram_min_mb: str = ""):
    """The choice before a measurement, checked by ``services.simple`` on every
    change; the Start button posts it to ``POST /api/experiments/simple``."""
    config = request.app.state.config
    conn = connect(request.app.state.db_path)
    try:
        setup = simple.prepare(
            conn, config, question=question, model_id=model_id, entry=entry,
            n_ctx=_positive(n_ctx), quick=quick,
            cache_quality=cache_quality, vram_limit_mb=_positive(vram_limit_mb),
            vram_min_mb=_positive(vram_min_mb))
        models = [_model_view(m) for m in simple.usable_models(conn)]
    finally:
        conn.close()
    slider = None
    if setup.vram_max_mb and setup.vram_max_mb > simple.VRAM_LIMIT_MIN_MB:
        # A slider counts its steps from the low end, so that end is moved to
        # make the top one of them.
        step, low, top = simple.VRAM_LIMIT_STEP_MB, simple.VRAM_LIMIT_MIN_MB, setup.vram_max_mb
        slider = {"min": low + (top - low) % step, "max": top, "step": step,
                  "value": setup.vram_limit_mb or top,
                  "least_min": top % step, "least": setup.vram_min_mb or top % step,
                  "total": setup.vram_total_mb}
    swap = simple.llamaswap_models(config)
    queue = _queue_of(request)
    holders = {h["kind"] for h in queue.gpu_holders()} if queue is not None else set()
    chosen_id = setup.model["id"] if setup.model else None
    return templates.TemplateResponse(request, "beginner_start.html", {
        "setup": setup,
        "slider": slider,
        "models": models,
        "entries": [str(name) for name in swap[1]] if swap else [],
        "holders": sorted(holders),
        "n_ctx_min": simple.N_CTX_MIN,
        "up_to": duration(setup.seconds) if setup.seconds else None,
        "request_body": {
            "question": setup.question, "model_id": chosen_id, "entry": setup.entry,
            "n_ctx": setup.n_ctx, "quick": setup.quick,
            "cache_quality": setup.cache_quality, "vram_limit_mb": setup.vram_limit_mb,
            "vram_min_mb": setup.vram_min_mb,
        },
    })


@router.get("/results")
def beginner_results(request: Request, experiment_id: int | None = None):
    """``/results``: one experiment, by default the newest (``list_experiments``
    orders by id). A ``simple`` experiment gets its own page; older ones of
    other strategies keep the ranked view from ``services.results``."""
    # The page must never claim a blocked run is running: pass the queue's
    # public state. state_dict() is plain data - nothing here imports the runner.
    queue = _queue_of(request)
    queue_state = queue.state_dict() if queue is not None else None
    conn = connect(request.app.state.db_path)
    try:
        if experiment_id is None:
            experiments = list_experiments(conn)
            experiment = experiments[-1] if experiments else None
        else:
            experiment = get_experiment(conn, experiment_id)
            if experiment is None:
                raise HTTPException(status_code=404,
                                    detail=f"unknown experiment id {experiment_id}")
        is_simple = ((experiment or {}).get("strategy") or {}).get("type") == "simple"
        if is_simple:
            view = simple_view(conn, request.app.state.config, experiment, queue_state)
        else:
            view = results_view(conn, experiment, queue_state) if experiment else None
    finally:
        conn.close()
    template = "beginner_simple.html" if is_simple else "beginner_results.html"
    return templates.TemplateResponse(request, template, {"view": view})
