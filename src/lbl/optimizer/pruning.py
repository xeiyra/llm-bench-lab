"""Staged evaluation + constraint pruning (SPEC §7.4, plan-m5 deliverable 2).

Phase-1 stage order: throughput / server-latency first, concurrency LAST. A
constraint may only gate stages AFTER the stage that measures its metric, so the
experiment validator rejects (a) a declared module order with concurrency not
last and (b) a constraint whose metric no selected module (or telemetry) can
measure. At runtime the server stage checks constraints after each module and
prunes the trial when one is violated (stored ``pruned``, told FAIL).

Metric -> value aggregation uses the median over the metric's measurement rows
(SPEC §7.3: a trial reports the median over repetitions). A missing metric skips
its constraint (explicit-null semantics: never fabricated as 0). Defaults when
no constraints are declared: ``vram_peak_mb <= vram_budget_mb - margin`` and
``ram_min_available_mb >= ram_free_floor_mb``; a default whose threshold cannot
be resolved is dropped.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from ..benchmarks import MODULE_NAMES

# Metric names each Phase-1 module produces (SPEC §5.5/§5.6/§6 canonical names;
# keys align with benchmarks.MODULE_NAMES — the tuples are per-module data).
MODULE_METRICS: dict[str, tuple[str, ...]] = {
    "throughput": ("pp_tps", "tg_tps"),
    "server_latency": ("ttft_ms", "tg_tps", "pp_tps", "total_latency_ms"),
    "agent_replay": ("step_s", "pp_tps", "tg_tps", "ttft_ms", "draft_accept_rate"),
    "concurrency": ("agg_tps", "req_tps_p50", "req_tps_p95",
                    "ttft_p50_ms", "ttft_p95_ms"),
}

# Telemetry metrics are measured throughout the trial (never a module stage);
# their peak/average is only final at teardown, so they cannot prune mid-run.
TELEMETRY_METRICS: tuple[str, ...] = (
    "vram_peak_mb", "ram_min_available_mb", "load_time_s", "power_avg_w",
    "temp_peak_c",
)

# Phase-1 stage order: concurrency is the last stage.
LAST_STAGE = "concurrency"

COMPARATORS: dict[str, Callable[[float, float], bool]] = {
    "<=": lambda value, limit: value <= limit,
    ">=": lambda value, limit: value >= limit,
    "<": lambda value, limit: value < limit,
    ">": lambda value, limit: value > limit,
    "==": lambda value, limit: value == limit,
}


def measurable_metrics(modules: Sequence[str]) -> set[str]:
    """Every metric the selected modules (plus telemetry) can produce."""
    metrics = set(TELEMETRY_METRICS)
    for module in modules:
        metrics.update(MODULE_METRICS.get(module, ()))
    return metrics


def validate_staging(modules: Sequence[str], constraints: Sequence[dict[str, Any]]
                     ) -> None:
    """Experiment create/patch gate (SPEC §7.4). Raises ValueError when a module
    name is not registered (benchmarks.MODULE_NAMES), when the declared module
    order puts concurrency before another stage, or when a constraint names a
    metric nothing selected can measure."""
    modules = list(modules or [])
    unknown = [name for name in modules if name not in MODULE_NAMES]
    if unknown:
        raise ValueError(
            f"unknown module(s): {', '.join(unknown)} (registered: "
            f"{', '.join(MODULE_NAMES)})"
        )
    if LAST_STAGE in modules and modules.index(LAST_STAGE) != len(modules) - 1:
        raise ValueError(
            f"module order invalid: {LAST_STAGE!r} must be the last stage "
            f"(Phase-1 order: throughput/server-latency -> concurrency); got {modules}"
        )
    measurable = measurable_metrics(modules)
    for constraint in constraints or []:
        metric = (constraint or {}).get("metric")
        if metric and metric not in measurable:
            raise ValueError(
                f"constraint metric {metric!r} is not measurable by the selected "
                f"modules {modules} (a constraint may only gate stages after the "
                f"stage that measures its metric)"
            )


def resolve_constraints(raw_constraints: Sequence[dict[str, Any]], *,
                        budgets: dict[str, Any] | None = None,
                        margin_mb: int = 0,
                        ram_free_floor_mb: int | None = None
                        ) -> list[dict[str, Any]]:
    """Stored constraints -> resolved ``{metric, comparator, threshold}`` list.
    An explicit ``threshold`` wins; otherwise ``source`` resolves it. A
    constraint whose threshold cannot be resolved is dropped (unresolvable)."""
    resolved: list[dict[str, Any]] = []
    for constraint in raw_constraints or []:
        constraint = constraint or {}
        metric = constraint.get("metric")
        comparator = constraint.get("comparator", "<=")
        if comparator not in COMPARATORS or not metric:
            continue
        threshold = constraint.get("threshold")
        if threshold is None:
            threshold = _threshold_from_source(constraint.get("source"),
                                              budgets=budgets, margin_mb=margin_mb,
                                              ram_free_floor_mb=ram_free_floor_mb)
        if threshold is None:
            continue  # unresolvable threshold: dropped, never guessed
        resolved.append({"metric": metric, "comparator": comparator,
                         "threshold": float(threshold)})
    return resolved


def _threshold_from_source(source: Any, *, budgets: dict[str, Any] | None,
                           margin_mb: int, ram_free_floor_mb: int | None) -> float | None:
    if source == "vram_budget_mb" and budgets and budgets.get("vram_budget_mb") is not None:
        return float(budgets["vram_budget_mb"]) - margin_mb
    if source == "ram_budget_mb" and budgets and budgets.get("ram_budget_mb") is not None:
        return float(budgets["ram_budget_mb"]) - margin_mb
    if source == "ram_free_floor_mb" and ram_free_floor_mb is not None:
        return float(ram_free_floor_mb)
    return None


def default_constraints(*, budgets: dict[str, Any] | None = None, margin_mb: int = 0,
                        ram_free_floor_mb: int | None = None) -> list[dict[str, Any]]:
    """SPEC §7.4 defaults when an experiment declares none. Unresolvable
    thresholds are dropped."""
    return resolve_constraints(
        [
            {"metric": "vram_peak_mb", "comparator": "<=", "source": "vram_budget_mb"},
            {"metric": "ram_min_available_mb", "comparator": ">=",
             "source": "ram_free_floor_mb"},
        ],
        budgets=budgets, margin_mb=margin_mb, ram_free_floor_mb=ram_free_floor_mb,
    )


def effective_constraints(raw_constraints: Sequence[dict[str, Any]], *,
                         budgets: dict[str, Any] | None = None, margin_mb: int = 0,
                         ram_free_floor_mb: int | None = None) -> list[dict[str, Any]]:
    """Declared constraints when present, else the SPEC defaults."""
    if raw_constraints:
        return resolve_constraints(raw_constraints, budgets=budgets,
                                   margin_mb=margin_mb,
                                   ram_free_floor_mb=ram_free_floor_mb)
    return default_constraints(budgets=budgets, margin_mb=margin_mb,
                               ram_free_floor_mb=ram_free_floor_mb)


def is_violated(value: float | None, constraint: dict[str, Any]) -> bool:
    """True when a resolved constraint is violated. A missing metric value
    (None) never violates (explicit-null semantics: the constraint is skipped)."""
    if value is None:
        return False
    comparator = constraint.get("comparator", "<=")
    fn = COMPARATORS.get(comparator)
    if fn is None:
        return False
    return not fn(float(value), float(constraint["threshold"]))


def violated_constraints(metrics_by_name: dict[str, float | None],
                         constraints: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The resolved constraints violated by a metric-value map (None values skip)."""
    return [c for c in constraints if is_violated(metrics_by_name.get(c["metric"]), c)]
