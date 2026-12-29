"""Server latency module (SPEC §5.5, plan-m3 deliverable 1).

Probes a healthy llama-server with fixed prompts of known token counts.

SPEC §5.7 defaults (every value overridable per experiment via the trial
config): depths [512, 2048, 8192, 32768] clamped to ``n_ctx`` minus the generation
reserve, repetitions 3, deterministic filler text verified with ``/tokenize``,
prefix-cache test on by default. Requests are pinned (SPEC §5.7): ``/completion``
plain prompt (never ``/chat/completions``), ``temperature: 0``, fixed seed,
``ignore_eos: true``, explicit ``n_predict``, streaming for TTFT.

Field names verified against the llama.cpp source at commit 451ada150
(plan-m3 P3):
- request fields ``seed`` (server-schema.cpp:179, -1 = random), ``ignore_eos``
  (server-schema.cpp:443), ``stream`` (server-schema.cpp:25); ``n_predict``
  overrides ``max_tokens`` (server-common.cpp:1329-1330).
- ``/tokenize``: POST body ``{"content": ...}``, reply ``{"tokens": [...]}``
  (server-context.cpp:6517-6554).
- ``timings`` is a TOP-LEVEL key of ``/completion`` replies: the non-streaming
  reply is ``{"timings", stats.to_json()}`` (server-task.cpp:359) and streaming
  events carry ``timings`` once stats are set (server-task.cpp:1148-1150).
  Timing fields (server_slot_stats::to_json, server-common.cpp ~149-165):
  ``cache_n, prompt_n, prompt_ms, prompt_per_token_ms, prompt_per_second,
  predicted_n, predicted_ms, predicted_per_token_ms, predicted_per_second``.
- SSE wire format ``data: {json}\\n\\n`` (server-common.cpp:2001/2021).

Metrics (SPEC §6 canonical names): ``ttft_ms`` is client-measured (request send
to first SSE event); ``tg_tps``/``pp_tps`` derive from timings as
``n / ms * 1000``; ``total_latency_ms`` = ``prompt_ms + predicted_ms`` from
timings (plan-m3: parse timings into these three, ttft client-measured). Raw
per-repetition samples persist with ``samples_source=raw``; the trial reports
medians (SPEC §7.3). Cold repetitions use distinct filler prompts so no
repetition is a cache hit; the prefix-cache probe re-sends the last cold prompt
once, and its ``ttft_ms``/``pp_tps`` are stored as separate rows tagged
``prefix_cache: true`` (SPEC §5.5/§5.7, plan-m3 decision).
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx

from ..pins import N_GEN as DEFAULT_N_GEN
from ..pins import REPETITIONS as DEFAULT_REPETITIONS
from ..pins import SERVER_DEPTHS as DEFAULT_DEPTHS
from . import ModuleOutcome, measurement_row

MODULE = "server_latency"

# SPEC §5.7 defaults (overridable via the trial config); the sampling values
# come from lbl.pins (aliased to this module's names). DEFAULT_PREFIX_CACHE is
# a server-latency feature default, not a §5.7 sampling pin.
DEFAULT_PREFIX_CACHE = True

# Pinned sampling (SPEC §5.7): fixed values so runs stay comparable.
TEMPERATURE = 0
SAMPLING_SEED = 42
FILLER_SEED = 20251217  # deterministic filler text seed (SPEC §5.7)

# /tokenize verification: at most MAX_TOKENIZE_ATTEMPTS build/verify rounds,
# then fail "other" with an excerpt (plan-m3 decision).
MAX_TOKENIZE_ATTEMPTS = 3

# Warm-up probe (SPEC §5.4 step 4, discarded): absorbs first-request cold
# effects. tests/fakes.py bakes this exact string and excludes it from error
# injection and prefix-cache bookkeeping.
WARMUP_PROMPT = "llm-bench-lab:warmup"

REQUEST_TIMEOUT_S = 60.0

# Fixed vocabulary for the deterministic filler (SPEC §5.7: "fixed filler seed").
_VOCAB = (
    "the", "of", "and", "to", "in", "a", "is", "that", "for", "it", "with",
    "as", "was", "on", "be", "at", "by", "this", "had", "not", "are", "but",
    "from", "or", "have", "an", "they", "which", "one", "you", "were", "her",
)


class PromptVerificationError(Exception):
    """The filler prompt could not be verified to the target token count."""


@dataclass
class RequestSample:
    """One /completion measurement. Rates are None when the server reports a
    zero/absent duration (division would be meaningless, never fabricated)."""

    ttft_ms: float | None
    pp_tps: float | None
    tg_tps: float | None
    total_latency_ms: float | None
    prompt_n: int | None
    predicted_n: int | None
    timings: dict[str, Any]


def build_filler_prompt(word_count: int, seed_offset: int = 0) -> str:
    """Deterministic filler: ``word_count`` words from a fresh RNG seeded
    ``FILLER_SEED + seed_offset`` (same count + offset -> same prompt)."""
    rng = random.Random(FILLER_SEED + seed_offset)
    return " ".join(rng.choice(_VOCAB) for _ in range(word_count))


async def _tokenize(client: httpx.AsyncClient, base_url: str, prompt: str) -> int:
    response = await client.post(f"{base_url}/tokenize", json={"content": prompt})
    response.raise_for_status()
    tokens = (response.json() or {}).get("tokens") or []
    return len(tokens)


async def verified_prompt(client: httpx.AsyncClient, base_url: str, target_tokens: int,
                          seed_offset: int = 0) -> tuple[str, int]:
    """Build a deterministic filler prompt and verify its token count with the
    server's ``/tokenize``; adjust the word count by the reported delta over at
    most ``MAX_TOKENIZE_ATTEMPTS`` rounds, then raise PromptVerificationError
    with an excerpt (plan-m3). Returns ``(prompt, verified_count)``; the
    VERIFIED count is what gets recorded as ``context_depth``."""
    words = target_tokens  # one filler word ~= one token: starting estimate
    excerpt = ""
    prompt = ""
    for attempt in range(MAX_TOKENIZE_ATTEMPTS):
        prompt = build_filler_prompt(words, seed_offset)
        count = await _tokenize(client, base_url, prompt)
        if count == target_tokens:
            return prompt, count
        excerpt = (f"attempt {attempt + 1}: target {target_tokens} tokens, "
                   f"/tokenize reported {count} for {words} filler words")
        words += target_tokens - count
    raise PromptVerificationError(
        f"prompt token count not verified for target {target_tokens}: {excerpt}; "
        f"prompt excerpt: {prompt[:200]!r}"
    )


def _derive_timings(timings: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    """timings -> (pp_tps, tg_tps, total_latency_ms). Rates are ``n / ms * 1000``
    ; total is ``prompt_ms + predicted_ms`` from
    timings (plan-m3), not client wall time."""

    def number(value: Any) -> float | None:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    prompt_n, prompt_ms = timings.get("prompt_n"), number(timings.get("prompt_ms"))
    predicted_n, predicted_ms = timings.get("predicted_n"), number(timings.get("predicted_ms"))
    pp = (prompt_n * 1000.0 / prompt_ms
          if prompt_n and prompt_ms is not None and prompt_ms > 0 else None)
    tg = (predicted_n * 1000.0 / predicted_ms
          if predicted_n and predicted_ms is not None and predicted_ms > 0 else None)
    total = None
    if prompt_ms is not None or predicted_ms is not None:
        total = (prompt_ms or 0.0) + (predicted_ms or 0.0)
    return pp, tg, total


async def measure_request(client: httpx.AsyncClient, base_url: str, prompt: str, *,
                          n_predict: int, stream: bool = True) -> RequestSample:
    """One pinned /completion request (SPEC §5.7: temperature 0, fixed seed,
    ignore_eos, explicit n_predict). Streaming measures TTFT from the first SSE
    event (``data: {json}``); ``timings`` is read from the last event/reply
    carrying it (top-level key, server-task.cpp). Non-streaming is supported
    (SPEC §5.5) but yields no TTFT."""
    body = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": TEMPERATURE,
        "seed": SAMPLING_SEED,
        "ignore_eos": True,
        "stream": stream,
    }
    url = f"{base_url}/completion"
    started = time.perf_counter()
    ttft_ms: float | None = None
    timings: dict[str, Any] = {}
    if stream:
        async with client.stream("POST", url, json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                try:
                    payload = json.loads(line[len("data:"):].strip())
                except json.JSONDecodeError:
                    continue  # tolerant reader: malformed event, never a crash
                if not isinstance(payload, dict):
                    continue
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - started) * 1000.0
                if isinstance(payload.get("timings"), dict):
                    timings = payload["timings"]
    else:
        response = await client.post(url, json=body)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and isinstance(payload.get("timings"), dict):
            timings = payload["timings"]
    pp, tg, total = _derive_timings(timings)
    return RequestSample(ttft_ms=ttft_ms, pp_tps=pp, tg_tps=tg, total_latency_ms=total,
                         prompt_n=timings.get("prompt_n"),
                         predicted_n=timings.get("predicted_n"), timings=timings)


async def warmup(client: httpx.AsyncClient, port: int) -> None:
    """One discarded /completion request before the modules (SPEC §5.4 step 4)."""
    body = {"prompt": WARMUP_PROMPT, "n_predict": 1, "temperature": TEMPERATURE,
            "seed": SAMPLING_SEED, "ignore_eos": True, "stream": False}
    response = await client.post(f"http://127.0.0.1:{port}/completion", json=body)
    response.raise_for_status()


def _depth_rows(depth: int, samples: list[RequestSample]) -> list[dict[str, Any]]:
    rows = [
        measurement_row(module=MODULE, metric="ttft_ms", context_depth=depth,
                        concurrency=None, unit="ms", samples_source="raw",
                        samples=[s.ttft_ms for s in samples]),
        measurement_row(module=MODULE, metric="tg_tps", context_depth=depth,
                        concurrency=None, unit="tok/s", samples_source="raw",
                        samples=[s.tg_tps for s in samples]),
        measurement_row(module=MODULE, metric="pp_tps", context_depth=depth,
                        concurrency=None, unit="tok/s", samples_source="raw",
                        samples=[s.pp_tps for s in samples]),
        measurement_row(module=MODULE, metric="total_latency_ms", context_depth=depth,
                        concurrency=None, unit="ms", samples_source="raw",
                        samples=[s.total_latency_ms for s in samples]),
    ]
    return [row for row in rows if row is not None]


def _prefix_cache_rows(depth: int, probe: RequestSample) -> list[dict[str, Any]]:
    """SPEC §5.5: the second identical prompt's TTFT and pp_tps only, as
    separate rows tagged ``prefix_cache: true`` (never mixed with cold rows)."""
    tags = {"prefix_cache": True}
    rows = [
        measurement_row(module=MODULE, metric="ttft_ms", context_depth=depth,
                        concurrency=None, unit="ms", samples_source="raw",
                        samples=[probe.ttft_ms], tags=tags),
        measurement_row(module=MODULE, metric="pp_tps", context_depth=depth,
                        concurrency=None, unit="tok/s", samples_source="raw",
                        samples=[probe.pp_tps], tags=tags),
    ]
    return [row for row in rows if row is not None]


async def run(client: httpx.AsyncClient, port: int, config: dict[str, Any]) -> ModuleOutcome:
    """Measure server latency per depth. Failures classify as ``other`` with an
    excerpt (SPEC §5.4 taxonomy); rows produced before the failure are kept."""
    base_url = f"http://127.0.0.1:{port}"
    depths = config.get("server_depths") or DEFAULT_DEPTHS
    repetitions = int(config.get("repetitions") or DEFAULT_REPETITIONS)
    n_gen = int(config.get("n_gen") or DEFAULT_N_GEN)
    prefix_cache = bool(config.get("prefix_cache", DEFAULT_PREFIX_CACHE))
    n_ctx = config.get("n_ctx")
    outcome = ModuleOutcome()
    try:
        for depth_idx, target in enumerate(depths):
            depth = int(target)
            if n_ctx:
                depth = min(depth, int(n_ctx) - n_gen)  # SPEC §5.5 clamp
                if depth <= 0:
                    outcome.notes.append(
                        f"depth {target} skipped: n_ctx {n_ctx} minus generation "
                        f"reserve {n_gen} leaves no room")
                    continue
            prompt = ""
            verified = depth
            samples: list[RequestSample] = []
            for rep in range(repetitions):
                # Distinct filler per (depth, rep): the same RNG sequence across
                # depths shares a prefix, which the real server's prompt cache
                # then serves (live: a 2048-token prompt evaluated only 1540).
                prompt, verified = await verified_prompt(
                    client, base_url, depth,
                    seed_offset=depth_idx * repetitions + rep)
                samples.append(await measure_request(client, base_url, prompt,
                                                     n_predict=n_gen))
            outcome.measurements.extend(_depth_rows(verified, samples))
            if prefix_cache and samples:
                probe = await measure_request(client, base_url, prompt, n_predict=n_gen)
                outcome.measurements.extend(_prefix_cache_rows(verified, probe))
    except PromptVerificationError as exc:
        return ModuleOutcome(failure_reason="other", failure_excerpt=str(exc))
    except httpx.HTTPError as exc:
        return ModuleOutcome(failure_reason="other",
                             failure_excerpt=f"server latency request failed: {exc}")
    return outcome
