"""Experiment review/estimate service (plan-m4 deliverable 3).

Shared by ``GET /api/experiments/{id}/estimate`` and ``POST
/api/experiments/estimate`` (pre-create body): expand the space through the
strategy, gate each config (M2-style excerpts + the validity registry),
estimate placement against the budgets, and add the heuristic time estimate.
The review shows the expanded trial count, the time estimate and the placement
estimates (SPEC §9.4); it never launches anything.
"""

from __future__ import annotations

from typing import Any

from .. import gate
from ..config import Config
from ..db.repo import create_experiment, get_build, get_model
from ..optimizer import build_configs, estimate_experiment_seconds
from ..optimizer.simple_search import max_trials
from ..placement import estimate_placement, read_model_header, resolve_budgets


def simple_budgets(app_config: Config, build: dict[str, Any], device: str,
                   vram_band: dict[str, float] | None = None,
                   vram_limit_mb: int | None = None) -> dict[str, float] | None:
    """The memory limits of a simple search: the VRAM and RAM budgets less the
    margin, VRAM cut to the owner's limit and then narrowed to the memory-use
    choice. None when unknown."""
    entry = next((d for d in build.get("devices") or [] if d.get("device") == device), None)
    budgets = resolve_budgets(app_config, entry, app_config.proc_root)
    if budgets is None:
        return None
    band = vram_band or {}
    margin = app_config.placement_margin_mb
    vram = budgets["vram_budget_mb"]
    if vram_limit_mb is not None:
        vram = min(vram, vram_limit_mb)
    vram -= margin
    return {"vram_budget_mb": vram * band.get("max_pct", 100) / 100,
            "vram_floor_mb": vram * band.get("min_pct", 0) / 100,
            "ram_budget_mb": budgets["ram_budget_mb"] - margin}


def numeric(start: dict[str, Any]) -> dict[str, Any]:
    """llama-swap values are strings; the estimate needs numbers."""
    return {key: int(value) if isinstance(value, str) and value.isdecimal() else value
            for key, value in start.items()}


def create_simple_experiment(conn, app_config: Config, *, name: str, build_id: int,
                             model_id: int, device: str, start: dict[str, Any],
                             new_model: bool, quick: bool,
                             vram_band: dict[str, float] | None = None,
                             vram_limit_mb: int | None = None,
                             allow_igpu: bool = False,
                             info: dict[str, Any] | None = None) -> int:
    """Create a ``simple`` experiment (plan-simple-mode phase 5) holding
    everything the search needs to replay after a restart; start it with
    ``QueueService.enqueue_simple``. ``start``: ``build_start_point``'s settings,
    or ``split_command``'s for a current entry, with ``n_ctx``. ``vram_band``:
    ``min_pct``/``max_pct`` of the VRAM budget, the memory-use choice.
    ``vram_limit_mb``: the most VRAM the model may use, None for no limit.
    ``info``: what the results page needs to know, not read by the search."""
    build = get_build(conn, build_id)
    model = get_model(conn, model_id)
    if build is None or model is None:
        raise ValueError("unknown build or model")
    tensors, facts = read_model_header(model)
    if tensors is None or facts is None:
        raise ValueError("cannot read the model file")
    if not start.get("n_ctx"):
        raise ValueError("start settings need n_ctx")
    start = {key: value for key, value in numeric(start).items()
             if key not in ("device", "modules")}
    entry = next((d for d in build.get("devices") or [] if d.get("device") == device), None)
    budgets = simple_budgets(app_config, build, device, vram_band, vram_limit_mb)
    if budgets is not None:
        if not new_model:
            # No tighter than what runs today, by the same estimate.
            today = estimate_placement(facts, tensors, start,
                                       sidecars=model.get("sidecar_files") or [])
            budgets = {
                "vram_budget_mb": max(budgets["vram_budget_mb"], today["vram_peak_mb"]),
                "vram_floor_mb": min(budgets["vram_floor_mb"], today["vram_peak_mb"]),
                "ram_budget_mb": max(budgets["ram_budget_mb"], today["ram_peak_mb"]),
            }
            if vram_limit_mb is not None:
                budgets["vram_budget_mb"] = min(budgets["vram_budget_mb"], vram_limit_mb)
    return create_experiment(conn, {
        "name": name,
        "model_ids": [model_id],
        "build_id": build_id,
        "devices": [device],
        "allow_igpu": allow_igpu,
        "modules": ["agent_replay"],
        # A rule nothing breaks, in place of the default memory constraints:
        # those would mark a trial pruned, and the search has its own limits.
        "constraints": [{"metric": "vram_peak_mb", "comparator": ">=", "threshold": 0}],
        "strategy": {
            "type": "simple", "start": start, "new_model": new_model, "quick": quick,
            "model": {"n_layers": int(facts.get("n_layer") or 0),
                      "is_moe": bool(facts.get("is_moe")),
                      "has_mtp": (facts.get("mtp_layers") or 0) > 0},
            "vram_total_mb": (entry or {}).get("vram_mb"),
            "budgets": budgets,
            "vram_limit_mb": vram_limit_mb,
            "info": info or {},
        },
    })


def review_configs(conn, app_config: Config, *, build_id: int | None,
                   model_ids: list[int], devices: list[str],
                   space: dict[str, Any], strategy: dict[str, Any],
                   modules: list[str], repetitions: int,
                   allow_igpu: bool) -> dict[str, Any]:
    """Full review payload for one experiment definition. Raises ValueError
    for unknown builds and space/strategy problems (cap, unknown types)."""
    build = get_build(conn, build_id) if build_id else None
    if build is None:
        raise ValueError(f"unknown build_id {build_id}")
    model = get_model(conn, model_ids[0]) if model_ids else None
    modules = list(modules or ["throughput"])
    allow_igpu = bool(allow_igpu)
    kind = (strategy or {}).get("type")
    if kind in ("bayesian", "simple"):
        # M5: ask-tell driven — no upfront expansion; the budget is the trial
        # count and validity gating happens per ask at queue time (plan-m5).
        # Simple mode (plan-simple-mode) is the same, with its largest count.
        if kind == "bayesian":
            count, n_ctx = int(strategy.get("count") or 0), None
            note = ("bayesian strategy is ask-tell driven: the trial count is the "
                    "budget; validity gating happens per ask at queue time, so no "
                    "upfront expansion or placement rows are shown")
        else:
            count = max_trials(bool(strategy.get("new_model")), bool(strategy.get("quick")))
            n_ctx = (strategy.get("start") or {}).get("n_ctx")
            note = ("simple strategy picks each trial from the results: the trial "
                    "count is the most it can take, so no upfront expansion or "
                    "placement rows are shown")
        return {
            "space": space or {},
            "strategy": strategy or {},
            "modules": modules,
            "repetitions": repetitions,
            "allow_igpu": allow_igpu,
            "expanded": count,
            "valid": None,
            "invalid": None,
            "rows": [],
            "note": note,
            "time_estimate_s": round(
                estimate_experiment_seconds(count, modules, repetitions, n_ctx), 1),
        }
    configs = build_configs(space or {}, strategy or {})
    bundle = gate.build_bundle(
        app_config, build=build, build_id=build_id, model=model,
        modules=modules, devices=list(devices or []),
        allow_igpu=allow_igpu, strategy=strategy or {},
    )
    rows: list[dict[str, Any]] = []
    for cfg in configs:
        cfg = dict(cfg)
        result = gate.gate_config(cfg, bundle)
        rows.append({
            "config": cfg, "device": result.device,
            "valid": not result.violations, "violations": result.violations,
            "placement": result.placement, "budgets": result.budgets,
        })

    valid_count = sum(1 for row in rows if row["valid"])
    return {
        "space": space or {},
        "strategy": strategy or {},
        "modules": modules,
        "repetitions": repetitions,
        "allow_igpu": allow_igpu,
        "expanded": len(rows),
        "valid": valid_count,
        "invalid": len(rows) - valid_count,
        "rows": rows,
        # Heuristic UI estimate over the configs that would actually queue
        # (invalid combos are filtered), not a promise (plan-m4 decision).
        "time_estimate_s": round(
            estimate_experiment_seconds(valid_count, modules, repetitions), 1),
    }