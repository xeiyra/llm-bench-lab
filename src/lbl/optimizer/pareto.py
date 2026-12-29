"""Pareto front for multi-objective experiments (SPEC §7.4, plan-m5 deliverable 3).

Dominance is direction-aware: an objective is ``maximize`` or ``minimize``. A
point ``a`` dominates ``b`` when ``a`` is at least as good as ``b`` on every
objective and strictly better on at least one. The front is the set of
non-dominated points (ties keep both, so the set is stable). No external
dependency — NSGA-II does the search, this computes the stored front.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

MAXIMIZE = "maximize"
MINIMIZE = "minimize"


def _better(a: float, b: float, direction: str) -> int:
    """+1 when ``a`` beats ``b``, -1 when it loses, 0 when equal."""
    if a == b:
        return 0
    good = (a > b) if direction == MAXIMIZE else (a < b)
    return 1 if good else -1


def dominates(a: Sequence[float], b: Sequence[float], directions: Sequence[str]) -> bool:
    """True when point ``a`` dominates point ``b`` (all objectives >= as good,
    at least one strictly better). Missing values (None) make dominance False:
    an unmeasured objective never proves dominance (explicit-null semantics)."""
    strictly_better = False
    for av, bv, direction in zip(a, b, directions):
        if av is None or bv is None:
            return False
        result = _better(float(av), float(bv), direction)
        if result < 0:
            return False
        if result > 0:
            strictly_better = True
    return strictly_better


def pareto_front(points: Iterable[tuple[Any, Sequence[float]]],
                 directions: Sequence[str]) -> list[Any]:
    """Ids of the non-dominated points, in input order. ``points`` is
    ``(id, values)``; ``values`` aligns with ``directions``. A point dominated
    by ANY other point is dropped; equal points both survive (no tie-break)."""
    items = list(points)
    front: list[Any] = []
    for i, (_id_i, values_i) in enumerate(items):
        dominated = any(
            i != j and dominates(values_j, values_i, directions)
            for j, (_id_j, values_j) in enumerate(items)
        )
        if not dominated:
            front.append(_id_i)
    return front


def objective_values(trial: dict[str, Any], objectives: Sequence[dict[str, Any]],
                     metric_lookup: dict[str, float | None]) -> list[float | None]:
    """One objective vector for a trial: the metric value per objective, in
    objective order. ``metric_lookup`` maps metric name -> value (None when the
    metric is missing — never fabricated as 0)."""
    return [metric_lookup.get(obj.get("metric")) for obj in objectives]
