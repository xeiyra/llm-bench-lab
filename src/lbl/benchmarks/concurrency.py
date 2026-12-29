"""Concurrency module (SPEC §5.6, plan-m3 deliverable 2).

Fires ``level`` pinned /completion requests concurrently against the healthy
server and reports, per level: aggregate tok/s (``agg_tps`` = total
``predicted_n`` / batch wall time * 1000), per-request tok/s p50/p95
(``req_tps_p50``/``req_tps_p95``, from each request's own timings), TTFT
p50/p95 (``ttft_p50_ms``/``ttft_p95_ms``, client-measured) and the error count
(recorded in the rows' ``tags.errors`` — SPEC §6 lists no canonical metric name
for it).

SPEC §5.6: the default level list is ``[1]``; an explicit choice of levels > 1
is allowed but flagged unverified on this hardware class. ``parallel_slots``
(the server's ``--parallel``) must be >= level, else the level is skipped with
a recorded reason (the runner logs it and emits it as an event). Requests use
distinct filler prompts of the same length so none is a prefix-cache hit.
Percentiles are nearest-rank (ceil), exact against the sample list. Rows persist with ``samples_source=aggregate``
(SPEC §4); raw per-request samples are not required by SPEC §5.6.
"""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any

import httpx

from . import ModuleOutcome, measurement_row
from .server_latency import DEFAULT_N_GEN, build_filler_prompt, measure_request

MODULE = "concurrency"

DEFAULT_LEVELS = (1,)
PROMPT_TOKENS = 64  # short fixed filler prompt per request (SPEC §5.6 pins no length)


def percentile(values: list[float], quantile: float) -> float:
    """Nearest-rank percentile (ceil method): p_q = sorted[ceil(q*n) - 1],
    clamped to the first element. Exact against the sample list offline."""
    ordered = sorted(values)
    rank = math.ceil(quantile * len(ordered))
    return ordered[max(rank - 1, 0)]


async def _run_level(client: httpx.AsyncClient, base_url: str, level: int,
                     n_gen: int) -> list[dict[str, Any]]:
    """One level: ``level`` concurrent pinned requests -> measurement rows."""
    prompts = [build_filler_prompt(PROMPT_TOKENS, seed_offset=i) for i in range(level)]
    started = time.perf_counter()
    results = await asyncio.gather(
        *(measure_request(client, base_url, prompt, n_predict=n_gen) for prompt in prompts),
        return_exceptions=True,
    )
    batch_wall_ms = (time.perf_counter() - started) * 1000.0

    samples = [r for r in results if not isinstance(r, BaseException)]
    errors = len(results) - len(samples)
    tags = {"errors": errors}
    rows: list[dict[str, Any]] = []

    total_predicted = sum(r.predicted_n or 0 for r in samples)
    agg_tps = (total_predicted * 1000.0 / batch_wall_ms
               if total_predicted and batch_wall_ms > 0 else None)
    agg_row = measurement_row(module=MODULE, metric="agg_tps", context_depth=None,
                              concurrency=level, unit="tok/s", samples_source="aggregate",
                              samples=[agg_tps], tags=tags)
    if agg_row is not None:
        rows.append(agg_row)

    tps = [r.tg_tps for r in samples if r.tg_tps is not None]
    ttfts = [r.ttft_ms for r in samples if r.ttft_ms is not None]
    for metric, quantile, values, unit in (
        ("req_tps_p50", 0.5, tps, "tok/s"),
        ("req_tps_p95", 0.95, tps, "tok/s"),
        ("ttft_p50_ms", 0.5, ttfts, "ms"),
        ("ttft_p95_ms", 0.95, ttfts, "ms"),
    ):
        if not values:
            continue  # every request errored: no percentile to report
        rows.append(measurement_row(module=MODULE, metric=metric, context_depth=None,
                                    concurrency=level, unit=unit,
                                    samples_source="aggregate",
                                    samples=[percentile(values, quantile)], tags=tags))
    return rows


async def run(client: httpx.AsyncClient, port: int, config: dict[str, Any]) -> ModuleOutcome:
    """Run the configured concurrency levels. A level above ``parallel_slots``
    is skipped with a recorded reason (SPEC §5.6); the trial still completes."""
    base_url = f"http://127.0.0.1:{port}"
    levels = config.get("concurrency_levels") or DEFAULT_LEVELS
    parallel_slots = int(config.get("parallel") or 1)
    n_gen = int(config.get("n_gen") or DEFAULT_N_GEN)
    outcome = ModuleOutcome()
    for level in levels:
        level = int(level)
        if level > parallel_slots:
            outcome.notes.append(
                f"concurrency level {level} skipped: requires parallel_slots >= "
                f"{level}, server has parallel={parallel_slots}")
            continue
        outcome.measurements.extend(await _run_level(client, base_url, level, n_gen))
    return outcome
