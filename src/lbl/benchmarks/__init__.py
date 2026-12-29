"""Phase-1 measurement modules (SPEC §5.5/§5.6, plan-m3): server latency, the
agent replay (plan-simple-mode phase 3) and concurrency. Throughput (llama-bench)
lives in the runner adapters; perplexity and evals are Phase 2 (M6+)."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any, Sequence

# SPEC §5.4 step 4: module order inside the server stage.
SERVER_MODULE_ORDER = ("server_latency", "agent_replay", "concurrency")

# Every runnable module name: the server modules in canonical order plus the
# bench stage's "throughput" (llama-bench, not a server module). The single
# validation set for experiment create/patch (S1, audit ST-9);
# optimizer.pruning's MODULE_METRICS aligns to it (tests/test_modules.py pins
# the seam).
MODULE_NAMES = SERVER_MODULE_ORDER + ("throughput",)


# Average uncached prompt tokens and output tokens of one coding-agent step.
STEP_PROMPT_TOKENS = 3548
STEP_OUTPUT_TOKENS = 1858


@dataclass
class ModuleOutcome:
    """One module's result: measurement rows (SPEC §4/§6 shape), an optional
    failure (reason + excerpt), and notes for the trial log (skip reasons, e.g.
    a concurrency level below ``parallel_slots``). M5: ``pruned`` when a staged
    constraint is violated after this module (SPEC §7.4) — the trial stops with
    status ``pruned`` and no failure_reason."""

    measurements: list[dict[str, Any]] = field(default_factory=list)
    failure_reason: str | None = None
    failure_excerpt: str | None = None
    notes: list[str] = field(default_factory=list)
    pruned: bool = False
    prune_excerpt: str | None = None


def measurement_row(*, module: str, metric: str, context_depth: int | None,
                    concurrency: int | None, unit: str,
                    samples: list[float | None], samples_source: str,
                    tags: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """One measurements-table row (SPEC §4 columns; the same shape the repo
    inserts and the bench adapter produces). None when no usable samples:
    missing values are dropped, never fabricated as zeros."""
    clean = [float(s) for s in samples if s is not None]
    if not clean:
        return None
    return {
        "module": module,
        "metric": metric,
        "context_depth": context_depth,
        "concurrency": concurrency,
        "unit": unit,
        "samples": clean,
        "samples_source": samples_source,
        "n": len(clean),
        "mean": statistics.fmean(clean),
        "median": statistics.median(clean),
        "stddev": statistics.stdev(clean) if len(clean) > 1 else 0.0,
        "min": min(clean),
        "max": max(clean),
        "tags": tags or {},
    }


def metric_value(measurements: Sequence[dict[str, Any]], metric: str) -> float | None:
    """A trial's value for one metric: the median over that metric's rows'
    medians (SPEC §7.3 median-over-repetitions). Rows tagged ``prefix_cache: true``
    are left out (plan-simple-mode phase 1): a cached repeat probe measures a warm
    cache hit, which inflates pp_tps and deflates ttft_ms. None when no cold row
    measured it."""
    medians = [row["median"] for row in measurements
               if row.get("metric") == metric and row.get("median") is not None
               and not (row.get("tags") or {}).get("prefix_cache")]
    if not medians:
        return None
    return float(statistics.median(medians))


def step_seconds(pp_tps: float | None, tg_tps: float | None) -> float | None:
    """Seconds for one coding-agent step, the score of simple mode (lower is
    better, plan-simple-mode "Score"). None when either speed is missing or zero."""
    if not pp_tps or not tg_tps:
        return None
    return STEP_PROMPT_TOKENS / pp_tps + STEP_OUTPUT_TOKENS / tg_tps


def telemetry_values(samples: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Aggregate telemetry samples into the constraint metrics (peak/min/mean).
    A metric with no samples is absent (its constraint is then skipped)."""
    out: dict[str, float] = {}
    vram = [s["vram_used_mb"] for s in samples if s.get("vram_used_mb") is not None]
    ram = [s["ram_available_mb"] for s in samples if s.get("ram_available_mb") is not None]
    power = [s["power_w"] for s in samples if s.get("power_w") is not None]
    temps = [s[col] for s in samples
             for col in ("temp_edge_c", "temp_junction_c") if s.get(col) is not None]
    if vram:
        out["vram_peak_mb"] = max(vram)
    if ram:
        out["ram_min_available_mb"] = min(ram)
    if power:
        out["power_avg_w"] = statistics.fmean(power)
    if temps:
        out["temp_peak_c"] = max(temps)
    return out
