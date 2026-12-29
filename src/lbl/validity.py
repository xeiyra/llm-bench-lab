"""Versioned validity rule registry (SPEC §5.2, plan-m4 deliverable 1).

Rules are code, not user logic: each has a stable id, runs at queue/start time
(the same gate point as M2 capability gating) and a violated rule fails the
trial with ``unsupported_config`` plus an excerpt naming the rule id + params
(the failure taxonomy stays closed). The experiment stores chosen rule params
under ``strategy.validity = {"rule_set": "m5-v4", "rules": {id: params}}``;
the UI exposes only the parameters, never the rule code.

The M2 queue gate checks (capability, device existence, iGPU exclusion,
extra_shards readability) stay FIRST in the queue with their exact pinned
excerpts; :func:`check_device` / :func:`check_extra_shards` here are the single
source of those strings so queue and review agree. The registry runs after
them and adds the rules M2 deferred (P6): batch/ubatch, fit exclusions,
context coverage, quant-KV/flash-attn, placement budget, placement floor,
reasoning/spec capability, draft-without-spec, vram band.
``extra_shards_readable`` fails ``other`` to match M2.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from . import llamacpp
from .core.capability import TOOLS
from .pins import N_GEN as DEFAULT_N_GEN
from .pins import SERVER_DEPTHS as SERVER_PROMPT_DEPTHS

RULE_SET_VERSION = "m5-v4"

# SPEC §5.5/§5.6: modules that need a server (n_ctx rules). Throughput-only
# trials size context from bench depths, so the context rules skip them.
# SERVER_PROMPT_DEPTHS / DEFAULT_N_GEN are the SPEC §5.7 pins, imported from
# lbl.pins (aliased to this module's names).

# Per-rule defaults overridable via experiment strategy.validity.rules.
DEFAULT_RULE_PARAMS: dict[str, dict[str, Any]] = {
    "n_ctx_covers_prompts": {"server_depths": list(SERVER_PROMPT_DEPTHS),
                             "n_gen": DEFAULT_N_GEN},
    "per_slot_context": {"server_depths": list(SERVER_PROMPT_DEPTHS)},
}


def check_device(device: str | None, device_by_name: dict[str, dict[str, Any]], *,
                 allow_igpu: bool = False) -> str | None:
    """Device validity excerpt (M2 pinned strings): None when valid."""
    entry = device_by_name.get(device)
    if entry is None:
        return f"device {device!r} not in the build's device table"
    if entry.get("is_igpu") and not allow_igpu:
        return f"device {device!r} is an iGPU (excluded from trials)"
    return None


def check_extra_shards(config: dict[str, Any]) -> str | None:
    """extra_shards readability excerpt (M2 pinned string): None when valid."""
    bad = [str(p) for p in (config.get("extra_shards") or [])
           if not Path(str(p)).is_file() or not os.access(str(p), os.R_OK)]
    return f"unreadable extra_shards: {', '.join(bad)}" if bad else None


def rule_params_from_strategy(strategy: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Rule params stored on the experiment: strategy.validity.rules."""
    validity = (strategy or {}).get("validity") or {}
    rules = validity.get("rules") or {}
    return rules if isinstance(rules, dict) else {}


class _Context:
    """Everything a rule needs for one candidate config."""

    def __init__(self, config: dict[str, Any], *, modules: list[str],
                 capabilities: dict[str, Any], device: str | None,
                 device_by_name: dict[str, dict[str, Any]], allow_igpu: bool,
                 mtp_layers: int | None, placement: dict[str, Any] | None,
                 budgets: dict[str, Any] | None, margin_mb: int) -> None:
        self.config = config
        self.modules = modules or ["throughput"]
        self.capabilities = capabilities or {}
        self.device = device
        self.device_by_name = device_by_name or {}
        self.allow_igpu = allow_igpu
        self.mtp_layers = mtp_layers
        self.placement = placement
        self.budgets = budgets
        self.margin_mb = margin_mb

    @property
    def uses_server(self) -> bool:
        return any(module != "throughput" for module in self.modules)

    def capability_present(self, key: str) -> bool:
        per_tool = (self.capabilities.get("tools")
                    or self.capabilities) if isinstance(self.capabilities, dict) else {}
        return any(bool(per_tool.get(tool, {}).get(key, False)) for tool in TOOLS)


# ----------------------------------------------------------------- the rules

def _rule_n_ubatch_le_n_batch(ctx: _Context, params: dict[str, Any]) -> str | None:
    ubatch = ctx.config.get("n_ubatch")
    batch = ctx.config.get("n_batch")
    if ubatch is not None and batch is not None and int(ubatch) > int(batch):
        return f"n_ubatch ({ubatch}) > n_batch ({batch})"
    return None


def _rule_n_ctx_explicit(ctx: _Context, params: dict[str, Any]) -> str | None:
    if not ctx.uses_server:
        return None
    if ctx.config.get("fit") in ("on", True, 1, "1"):
        return None  # fit adjusts the context itself
    if ctx.config.get("n_ctx") is None:
        return "n_ctx must be explicit for server modules unless fit=on"
    return None


def _rule_fit_exclusion(ctx: _Context, params: dict[str, Any]) -> str | None:
    if ctx.config.get("fit") not in ("on", True, 1, "1"):
        return None
    for key in ("n_gpu_layers", "n_ctx", "n_cpu_moe"):
        if ctx.config.get(key) is not None:
            return f"fit=on requires {key} unset (got {ctx.config[key]!r})"
    return None


def _rule_n_ctx_covers_prompts(ctx: _Context, params: dict[str, Any]) -> str | None:
    if "server_latency" not in ctx.modules:
        return None  # only that module sends prompts of these depths
    n_ctx = ctx.config.get("n_ctx")
    if n_ctx is None:
        return None  # n_ctx_explicit owns the missing-context case
    merged = {**DEFAULT_RULE_PARAMS["n_ctx_covers_prompts"], **(params or {})}
    needed = max(merged["server_depths"]) + merged["n_gen"]
    if int(n_ctx) < needed:
        return f"n_ctx ({n_ctx}) < max server depth + n_gen ({needed})"
    return None


def _rule_per_slot_context(ctx: _Context, params: dict[str, Any]) -> str | None:
    if ctx.uses_server and "server_latency" not in ctx.modules:
        return None  # the depths are that module's prompts
    parallel = ctx.config.get("parallel")
    if not isinstance(parallel, int) or isinstance(parallel, bool):
        return None  # only when parallel is explicit
    n_ctx = ctx.config.get("n_ctx")
    if n_ctx is None:
        return None
    merged = {**DEFAULT_RULE_PARAMS["per_slot_context"], **(params or {})}
    longest = max(merged["server_depths"])
    per_slot = int(n_ctx) / parallel
    if per_slot < longest:
        return (f"per-slot context n_ctx/parallel ({per_slot:g}) "
                f"< longest prompt ({longest})")
    return None


def _rule_quant_kv_needs_flash_attn(ctx: _Context, params: dict[str, Any]) -> str | None:
    flash = ctx.config.get("flash_attn")
    if flash not in ("off", False, 0, "0"):
        return None
    for key in ("type_k", "type_v"):
        cache_type = ctx.config.get(key)
        if isinstance(cache_type, str) and cache_type.startswith("q"):
            return f"{key}={cache_type} quantized KV requires flash_attn != off"
    return None


def _rule_device_valid(ctx: _Context, params: dict[str, Any]) -> str | None:
    if not ctx.device:
        return "device is empty (no implicit auto: iGPU trap)"
    return check_device(ctx.device, ctx.device_by_name, allow_igpu=ctx.allow_igpu)


def _rule_extra_shards_readable(ctx: _Context, params: dict[str, Any]) -> str | None:
    return check_extra_shards(ctx.config)


def _rule_placement_budget(ctx: _Context, params: dict[str, Any]) -> str | None:
    # Skipped when facts or budgets are unavailable (documented decision).
    if ctx.placement is None or ctx.budgets is None:
        return None
    vram_limit = ctx.budgets["vram_budget_mb"] - ctx.margin_mb
    ram_limit = ctx.budgets["ram_budget_mb"] - ctx.margin_mb
    vram_peak = ctx.placement["vram_peak_mb"]
    ram_peak = ctx.placement["ram_peak_mb"]
    if vram_peak > vram_limit:
        return (f"estimated vram_peak_mb {vram_peak:g} > vram_budget_mb "
                f"{vram_limit:g} (margin {ctx.margin_mb})")
    if ram_peak > ram_limit:
        return (f"estimated ram_peak_mb {ram_peak:g} > ram_budget_mb "
                f"{ram_limit:g} (margin {ctx.margin_mb})")
    return None


def _rule_placement_floor(ctx: _Context, params: dict[str, Any]) -> str | None:
    # Opt-in search focus: reject configs that do not use enough VRAM. Inert
    # until the experiment sets min_vram_mb; skipped when the placement
    # estimate is unavailable (header unreadable), mirroring placement_budget.
    floor = params.get("min_vram_mb")
    if floor is None or ctx.placement is None:
        return None
    vram_peak = ctx.placement["vram_peak_mb"]
    if vram_peak < float(floor):
        return (f"estimated vram_peak_mb {vram_peak:g} < min_vram_mb "
                f"{float(floor):g}")
    return None


def _rule_vram_usage_band(ctx: _Context, params: dict[str, Any]) -> str | None:
    # Configurable VRAM band, as a percentage of the free VRAM budget (raw,
    # before margin — placement_budget owns the hard cap). An upper bound alone
    # skips configs that crowd the budget; a lower bound also skips under-used
    # configs (likely slower — more CPU offload). Inert until the experiment
    # sets min_pct/max_pct; skipped when placement or budgets are unavailable,
    # mirroring placement_budget.
    lo = params.get("min_pct")
    hi = params.get("max_pct")
    if lo is None and hi is None:
        return None
    if ctx.placement is None or ctx.budgets is None:
        return None
    budget = ctx.budgets["vram_budget_mb"]
    if not budget or budget <= 0:
        return None
    peak = ctx.placement["vram_peak_mb"]
    pct = peak / budget * 100
    if hi is not None and pct > float(hi):
        return (f"estimated vram_peak_mb {peak:g} is {pct:.1f}% of budget "
                f"{budget:g}, above {float(hi):g}%")
    if lo is not None and pct < float(lo):
        return (f"estimated vram_peak_mb {peak:g} is {pct:.1f}% of budget "
                f"{budget:g}, below {float(lo):g}% (likely slower)")
    return None


def _rule_reasoning_capability(ctx: _Context, params: dict[str, Any]) -> str | None:
    for key in sorted(ctx.config):
        if not key.startswith("reasoning") or key not in llamacpp.ACCEPTS:
            continue
        if ctx.config.get(key) is None:
            continue
        if not ctx.capability_present(key):
            return f"{key} requires a build capability the build lacks"
    return None


def _rule_spec_capability(ctx: _Context, params: dict[str, Any]) -> str | None:
    spec_type = ctx.config.get("spec_type")
    if spec_type is None:
        return None
    if not ctx.capability_present("spec_type"):
        return "spec_type requires a build capability the build lacks"
    types = spec_type if isinstance(spec_type, (list, tuple)) else [spec_type]
    if "draft-mtp" in types and not (ctx.mtp_layers or 0) > 0:
        return "spec_type draft-mtp requires a model with mtp_layers > 0"
    return None


def _rule_spec_draft_needs_spec_type(ctx: _Context, params: dict[str, Any]) -> str | None:
    # Draft settings without speculative decoding do nothing: llama.cpp drops
    # them when spec_type is none (its default), so the trial would silently
    # measure the off case under a draft-setting label. Fail the combo fast.
    spec_type = ctx.config.get("spec_type")
    if isinstance(spec_type, (list, tuple)):
        if any(str(t) != "none" for t in spec_type):
            return None  # some spec type is on
    elif spec_type is not None and str(spec_type) != "none":
        return None
    for key in sorted(ctx.config):
        if key.startswith("spec_draft") and ctx.config.get(key) is not None:
            return f"{key} set but spec_type is off (none)"
    return None


# id -> (rule function, failure reason). extra_shards keeps M2's "other".
_RULES: dict[str, tuple[Callable[[_Context, dict[str, Any]], str | None], str]] = {
    "n_ubatch_le_n_batch": (_rule_n_ubatch_le_n_batch, "unsupported_config"),
    "n_ctx_explicit": (_rule_n_ctx_explicit, "unsupported_config"),
    "fit_exclusion": (_rule_fit_exclusion, "unsupported_config"),
    "n_ctx_covers_prompts": (_rule_n_ctx_covers_prompts, "unsupported_config"),
    "per_slot_context": (_rule_per_slot_context, "unsupported_config"),
    "quant_kv_needs_flash_attn": (_rule_quant_kv_needs_flash_attn, "unsupported_config"),
    "device_valid": (_rule_device_valid, "unsupported_config"),
    "extra_shards_readable": (_rule_extra_shards_readable, "other"),
    "placement_budget": (_rule_placement_budget, "unsupported_config"),
    "placement_floor": (_rule_placement_floor, "unsupported_config"),
    "vram_usage_band": (_rule_vram_usage_band, "unsupported_config"),
    "reasoning_capability": (_rule_reasoning_capability, "unsupported_config"),
    "spec_capability": (_rule_spec_capability, "unsupported_config"),
    "spec_draft_needs_spec_type": (_rule_spec_draft_needs_spec_type, "unsupported_config"),
}

# Stable rule ids, derived from the registry so ids and rules can never drift
# (experiment params key on these; unknown ids are ignored).
RULE_IDS = tuple(_RULES)


def validate_config(config: dict[str, Any], *, modules: list[str],
                    capabilities: dict[str, Any], device: str | None,
                    device_by_name: dict[str, dict[str, Any]],
                    allow_igpu: bool = False, mtp_layers: int | None = None,
                    placement: dict[str, Any] | None = None,
                    budgets: dict[str, Any] | None = None, margin_mb: int = 0,
                    params: dict[str, dict[str, Any]] | None = None
                    ) -> list[dict[str, Any]]:
    """All registry violations for one config (empty list = valid). Each
    violation: ``{rule, failure_reason, excerpt}`` with the rule id in the
    excerpt. Params override :data:`DEFAULT_RULE_PARAMS` per rule id."""
    ctx = _Context(config, modules=modules, capabilities=capabilities,
                   device=device, device_by_name=device_by_name,
                   allow_igpu=allow_igpu, mtp_layers=mtp_layers,
                   placement=placement, budgets=budgets, margin_mb=margin_mb)
    violations: list[dict[str, Any]] = []
    for rule_id, (rule_fn, reason) in _RULES.items():
        merged = {**DEFAULT_RULE_PARAMS.get(rule_id, {}), **(params or {}).get(rule_id, {})}
        detail = rule_fn(ctx, merged)
        if detail:
            violations.append({
                "rule": rule_id,
                "failure_reason": reason,
                "excerpt": f"{rule_id}: {detail}",
            })
    return violations