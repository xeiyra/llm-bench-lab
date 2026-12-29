"""Parameter space (SPEC §7.1, plan-m4 deliverable 3): five param types.

Space JSON is a flat ``{param: spec}`` map stored on the experiment:
``fixed(v)``, ``choice([v])``, ``int_range(lo, hi, step)``,
``log_int_range(lo, hi, factor)`` (int values when lo is int),
``float_range(lo, hi, step)``. Ranges are inclusive of ``hi``.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

# Plan-m4 decision: grid expansion cap; over the cap raises (the UI/review
# shows the error instead of queueing an unbounded Cartesian product).
MAX_GRID_CONFIGS = 10000

_PARAM_TYPES = ("fixed", "choice", "int_range", "log_int_range", "float_range")


def values_for(spec: Any) -> list[Any]:
    """One param spec -> ordered list of candidate values."""
    if not isinstance(spec, dict):
        raise ValueError(f"space param spec must be an object, got {spec!r}")
    kind = spec.get("type")
    if kind == "fixed":
        if "value" not in spec:
            raise ValueError("fixed space param needs 'value'")
        return [spec["value"]]
    if kind == "choice":
        values = list(spec.get("values") or [])
        if not values:
            raise ValueError("choice space param needs non-empty 'values'")
        return values
    if kind == "int_range":
        return _int_range(spec)
    if kind == "log_int_range":
        return _log_int_range(spec)
    if kind == "float_range":
        return _float_range(spec)
    raise ValueError(f"unknown space param type {kind!r} (expected one of {_PARAM_TYPES})")


def _bounds(spec: dict[str, Any]) -> tuple[float, float]:
    try:
        lo, hi = float(spec["lo"]), float(spec["hi"])
    except KeyError:
        raise ValueError(f"range spec needs 'lo' and 'hi': {spec!r}") from None
    if lo > hi:
        raise ValueError(f"range lo ({lo}) > hi ({hi})")
    return lo, hi


def _int_range(spec: dict[str, Any]) -> list[int]:
    lo, hi = _bounds(spec)
    step = float(spec.get("step", 1))
    if step < 1:
        raise ValueError(f"int_range step must be >= 1, got {step}")
    step = int(step)
    return list(range(int(lo), int(hi) + 1, step))


def _log_int_range(spec: dict[str, Any]) -> list[int]:
    lo, hi = _bounds(spec)
    factor = float(spec.get("factor", 1))
    if factor <= 1:
        raise ValueError(f"log_int_range factor must be > 1, got {factor}")
    if lo <= 0:
        raise ValueError(f"log_int_range lo must be > 0, got {lo}")
    int_values = float(lo).is_integer()
    values: list[float] = []
    current = lo
    while current <= hi:
        values.append(current)
        current *= factor
    if not values:
        raise ValueError(f"log_int_range produced no values in [{lo}, {hi}]")
    return [int(v) if int_values else round(v, 6) for v in values]


def _float_range(spec: dict[str, Any]) -> list[float]:
    lo, hi = _bounds(spec)
    step = float(spec.get("step", 0))
    if step <= 0:
        raise ValueError(f"float_range step must be > 0, got {step}")
    # Epsilon guard: (hi-lo)/step can land just below an integer in binary
    # floating point (e.g. 0.3-0.1 over 0.1 -> 1.999...), which would drop the
    # inclusive hi. Rounding to 6 dp keeps values clean.
    count = math.floor((hi - lo) / step + 1e-9) + 1
    return [round(lo + i * step, 6) for i in range(count)]


def expand_space(space: dict[str, Any]) -> list[dict[str, Any]]:
    """Cartesian expansion of the whole space, params in sorted key order
    (deterministic). Raises ValueError over :data:`MAX_GRID_CONFIGS`."""
    if not isinstance(space, dict):
        raise ValueError(f"space must be an object, got {space!r}")
    keys = sorted(space)
    pools = [values_for(space[key]) for key in keys]
    total = 1
    for pool in pools:
        total *= len(pool)
    if total > MAX_GRID_CONFIGS:
        raise ValueError(
            f"grid expansion yields {total} configs, over the cap of {MAX_GRID_CONFIGS}"
        )
    return [dict(zip(keys, combo)) for combo in itertools.product(*pools)]