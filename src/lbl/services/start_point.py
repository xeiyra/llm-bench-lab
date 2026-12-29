"""Starting-point builder (plan-simple-mode phase 2, D3).

The settings a NEW model starts from: the dense shape plus the shape axes the
cached file facts call for (MoE expert placement, MTP draft decoding), checked
against the memory budgets with the placement estimator (SPEC §5.3). Header-only
GGUF reads through ``placement.read_model_header``; no database, GPU, network
or model load. The llama-swap reader lives beside this in ``llamaswap.py``.
"""

from __future__ import annotations

from typing import Any

from ..placement import estimate_placement, read_model_header

# Starting-point constants (plan-simple-mode D3). BATCH: the server's default
# batch sizes; the starting point keeps them explicit. MOE_CACHE_MIB: the VRAM
# expert cache for host-resident experts. MTP draft limits mirror the wizard's
# defaults. DEFAULT_KV: q8_0 KV cache (the calibration baseline, SPEC §5.2).
BATCH = 1024
MOE_CACHE_MIB = 1024
MTP_DRAFT_N_MAX = 4
MTP_DRAFT_P_MIN = 0.2
DEFAULT_KV = "q8_0"


def _base_settings(cache_quality: str, n_ctx: int | None) -> dict[str, Any]:
    """The dense starting shape: every layer offloaded, flash attention on,
    KV cache at the chosen quality, explicit batch sizes, and the context the
    owner wants. Without ``n_ctx`` the estimate falls back to
    placement.BENCH_MAX_DEPTH, which is too low for a long-context model."""
    settings: dict[str, Any] = {
        "n_gpu_layers": "all",
        "flash_attn": "on",
        "type_k": cache_quality,
        "type_v": cache_quality,
        "n_batch": BATCH,
        "n_ubatch": BATCH,
    }
    if n_ctx is not None:
        settings["n_ctx"] = n_ctx
    return settings


def _fits(estimate: dict[str, Any], vram_budget_mb: int, ram_budget_mb: int) -> bool:
    return (estimate["vram_peak_mb"] <= vram_budget_mb
            and estimate["ram_peak_mb"] <= ram_budget_mb)


def build_start_point(model_row: dict[str, Any], *, vram_budget_mb: int,
                      ram_budget_mb: int, cache_quality: str = DEFAULT_KV,
                      n_ctx: int | None = None) -> dict[str, Any]:
    """``{settings, fits, estimate}`` for one model row (SPEC §5.3 estimate).

    MoE models get ``moe_cache_mib`` and the SMALLEST ``n_cpu_moe`` whose
    estimate fits (ascending scan, first fit wins); when no offload value fits
    the scan is exhausted: ``n_cpu_moe = n_layer`` and ``fits`` False. MTP
    models (``mtp_layers > 0``) get ``spec_type: draft-mtp`` with the draft
    limits. An unreadable header yields the dense shape with ``fits`` False
    and ``estimate`` None (the budget rule skips, documented)."""
    tensors, facts = read_model_header(model_row)
    if tensors is None or facts is None:
        return {"settings": _base_settings(cache_quality, n_ctx),
                "fits": False, "estimate": None}

    settings = _base_settings(cache_quality, n_ctx)
    is_moe = bool(facts.get("is_moe"))
    if is_moe:
        settings["moe_cache_mib"] = MOE_CACHE_MIB
    if (facts.get("mtp_layers") or 0) > 0:
        settings["spec_type"] = "draft-mtp"
        settings["spec_draft_n_max"] = MTP_DRAFT_N_MAX
        settings["spec_draft_p_min"] = MTP_DRAFT_P_MIN

    sidecars = model_row.get("sidecar_files") or []
    if is_moe:
        n_layer = facts.get("n_layer") or 0
        for cpu_moe in range(n_layer + 1):
            candidate = dict(settings, n_cpu_moe=cpu_moe)
            estimate = estimate_placement(facts, tensors, candidate,
                                          sidecars=sidecars)
            if _fits(estimate, vram_budget_mb, ram_budget_mb):
                return {"settings": candidate, "fits": True, "estimate": estimate}
        settings["n_cpu_moe"] = n_layer  # exhausted: maximum offload
        estimate = estimate_placement(facts, tensors, settings, sidecars=sidecars)
        return {"settings": settings, "fits": False, "estimate": estimate}

    estimate = estimate_placement(facts, tensors, settings, sidecars=sidecars)
    return {"settings": settings, "fits": _fits(estimate, vram_budget_mb,
                                                ram_budget_mb),
            "estimate": estimate}
