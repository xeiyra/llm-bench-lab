"""Queue-time gate module (S2 deepening, audit finding ST-1): the single
assembly point for config gating, shared by the three gate sites — the runner
queue (enqueue/resume), the bayesian ask loop and the experiments review
service.

Owns: device resolution, the M2 capability/device/shard checks (pinned
excerpts, early-exit), the one read-only GGUF header read per call, placement
estimation, budgets and the canonical config hash. Sites keep only their
post-gate behavior: queue inserts rejects, bayesian tells FAIL and re-samples,
review collects rows. The validity registry runs only when the M2 chain
passes — its device_valid/extra_shards rules would otherwise double-report a
config M2 already failed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import llamacpp
from . import placement as placement_mod
from .config import Config
from .core.capability import first_gpu
from .validity import (
    check_device,
    check_extra_shards,
    rule_params_from_strategy,
    validate_config,
)


@dataclass(frozen=True)
class Bundle:
    """Everything one gate call needs beyond the config itself: build/model
    context plus the pieces derived once per call — the device map, the one
    header read, the rule params and the model's mtp_layers."""

    app_config: Config
    build: dict[str, Any]
    build_id: int | None
    model: dict[str, Any] | None
    modules: list[str]
    devices: list[str]
    allow_igpu: bool
    strategy: dict[str, Any]
    device_by_name: dict[str, dict[str, Any]]
    tensors: Any | None
    facts: Any | None
    rule_params: dict[str, dict[str, Any]]
    mtp_layers: int | None


def build_bundle(app_config: Config, *, build: dict[str, Any],
                 build_id: int | None, model: dict[str, Any] | None,
                 modules: list[str], devices: list[str],
                 allow_igpu: bool, strategy: dict[str, Any]) -> Bundle:
    """Assemble one call's context: the device map from the build, one
    read-only GGUF header read (unreadable -> (None, None) -> no placement ->
    the budget rules skip), rule params from the strategy and mtp_layers."""
    device_by_name = {
        d.get("device"): d for d in (build.get("devices") or [])
        if isinstance(d, dict)
    }
    tensors, facts = (placement_mod.read_model_header(model)
                      if model else (None, None))
    return Bundle(
        app_config=app_config, build=build, build_id=build_id, model=model,
        modules=modules, devices=devices, allow_igpu=allow_igpu,
        strategy=strategy, device_by_name=device_by_name,
        tensors=tensors, facts=facts,
        rule_params=rule_params_from_strategy(strategy),
        mtp_layers=mtp_layers_of(model),
    )


def resolve_device(config: dict[str, Any], devices: list[str] | None,
                   default_devices: list[str],
                   device_table: list[dict[str, Any]] | None = None) -> str:
    """The device one config runs on: the config's own, else the experiment's
    first, else the app default, else the build's first graphics card ("" when
    it has none, which the device check then rejects)."""
    return (config.get("device")
            or (devices or [None])[0]
            or (default_devices or [None])[0]
            or first_gpu(device_table or [])
            or "")


def mtp_layers_of(model: dict[str, Any] | None) -> int | None:
    """mtp_layers from the model's cached facts (the spec-capability rule)."""
    return ((model or {}).get("metadata") or {}).get("facts", {}).get("mtp_layers")


def config_hash(model: dict[str, Any] | None, build_id: int | None,
                config: dict[str, Any], modules: list[str]) -> str:
    """The canonical config hash (the dedupe key): model identity + build +
    config + modules; device/modules are kept out of ``config`` by callers."""
    return llamacpp.config_hash(
        model_id=model["id"] if model else None,
        model_sha256=(model or {}).get("sha256"),
        build_id=build_id, config=config, modules=modules,
    )


@dataclass(frozen=True)
class GateResult:
    """One config's gate outcome: violations (empty = valid), the placement
    estimate, the budgets and the canonical config hash."""

    violations: list[dict[str, Any]]
    placement: dict[str, Any] | None
    budgets: dict[str, Any] | None
    config_hash: str
    device: str


def gate_config(config: dict[str, Any], bundle: Bundle) -> GateResult:
    """Gate one config: the M2 chain first (build capability, device
    validity, extra_shards readability — early-exit, pinned excerpts), then
    the validity registry only when M2 passes. Placement and budgets are
    always estimated (unreadable header -> None placement -> budget rules
    skip)."""
    device = resolve_device(config, bundle.devices,
                            bundle.app_config.default_devices,
                            list(bundle.device_by_name.values()))
    entry = bundle.device_by_name.get(device)
    placement = (placement_mod.estimate_placement(
        bundle.facts, bundle.tensors, config,
        sidecars=(bundle.model or {}).get("sidecar_files") or [])
        if bundle.tensors is not None and bundle.facts is not None else None)
    budgets = placement_mod.resolve_budgets(bundle.app_config, entry,
                                            bundle.app_config.proc_root)
    violations = _m2_chain(config, bundle, device)
    if not violations:
        violations = validate_config(
            config, modules=bundle.modules,
            capabilities=bundle.build.get("capabilities") or {},
            device=device, device_by_name=bundle.device_by_name,
            allow_igpu=bundle.allow_igpu, mtp_layers=bundle.mtp_layers,
            placement=placement, budgets=budgets,
            margin_mb=bundle.app_config.placement_margin_mb,
            params=bundle.rule_params,
        )
    return GateResult(violations=violations, placement=placement,
                      budgets=budgets, device=device,
                      config_hash=config_hash(bundle.model, bundle.build_id,
                                              config, bundle.modules))


def _m2_chain(config: dict[str, Any], bundle: Bundle,
              device: str) -> list[dict[str, Any]]:
    """The M2 queue-time checks with their pinned excerpts (SPEC §5.2,
    plan-m2 deliverable 3): capability gating, device existence + iGPU
    exclusion, extra_shards readability. Early-exit — one violation max."""
    # extra_args is passed through as it is: no build can "lack" it.
    unsupported = llamacpp.unsupported_config_keys(
        {key: value for key, value in config.items() if key != "extra_args"},
        bundle.build.get("capabilities") or {})
    if unsupported:
        return [{"rule": "build_capability",
                 "failure_reason": "unsupported_config",
                 "excerpt": f"build lacks: {', '.join(unsupported)}"}]
    device_error = check_device(device, bundle.device_by_name,
                                allow_igpu=bundle.allow_igpu)
    if device_error:
        return [{"rule": "device_valid",
                 "failure_reason": "unsupported_config",
                 "excerpt": device_error}]
    shards_error = check_extra_shards(config)
    if shards_error:
        return [{"rule": "extra_shards_readable",
                 "failure_reason": "other", "excerpt": shards_error}]
    return []