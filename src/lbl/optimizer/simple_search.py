"""Simple mode's search (plan-simple-mode phase 4).

:func:`next_step` replays the finished trials through the stages and returns
the first trial still missing, or the verdict. It keeps no state, so the queue
calls it again after each trial and after a restart. No GPU, database, web or
file access: speeds and memory readings come in with the trials.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

MIN_FREE_VRAM_MIB = 512
MIN_FREE_RAM_MIB = 1024
MIN_GAIN_PCT = 3.0
START_RETRIES = 3
OFFLOAD_TRIALS = 8
FINAL_RUNS = 3

_MTP = "draft-mtp"
_INT_KEYS = ("n_batch", "n_ubatch", "n_cpu_moe", "moe_cache_mib", "spec_draft_n_max")

Settings = dict[str, Any]


@dataclass(frozen=True)
class ModelShape:
    """The model facts the stages depend on: layer count, MoE, MTP heads."""

    n_layers: int
    is_moe: bool = False
    has_mtp: bool = False


@dataclass(frozen=True)
class Trial:
    """One finished trial. ``settings`` exactly as :class:`Next` handed them
    out; ``ok`` False when it failed; ``score`` is ``benchmarks.step_seconds``
    (lower is better); free memory is the lowest measured, in MiB. None means
    not measured: missing memory readings pass, a missing score does not.
    ``over_limit``: it used more graphics memory than the owner allows."""

    settings: Settings
    ok: bool
    score: float | None = None
    free_vram_mib: float | None = None
    free_ram_mib: float | None = None
    over_limit: bool = False


@dataclass(frozen=True)
class Next:
    """The trial to run now. ``stage``: start, mtp, offload, cache, batch, final."""

    settings: Settings
    stage: str
    label: str


@dataclass(frozen=True)
class Verdict:
    """``kind``: "switch" or "keep" (existing model), "use" (new model),
    "start_failed" (existing) or "nothing_worked" (new); the last two carry
    only ``start_settings``. ``settings``/``score`` are the choice,
    ``best_*`` the fastest other finalist (None when there is none). Scores are
    medians of the final runs. ``gain_pct``: how much faster per step the
    choice is than the start (None when the start dropped out).
    ``variation_pct``: slowest over fastest of identical runs."""

    kind: str
    start_settings: Settings
    settings: Settings | None = None
    start_score: float | None = None
    score: float | None = None
    gain_pct: float | None = None
    variation_pct: float | None = None
    best_settings: Settings | None = None
    best_score: float | None = None


def model_vram_mib(peak: float | None, baseline: float | None) -> float | None:
    """What the model itself used: the card's peak less what other programs
    held before the start. None when either was not measured."""
    return None if peak is None or baseline is None else max(0.0, peak - baseline)


def over_limit(peak: float | None, baseline: float | None, limit: float | None) -> bool:
    used = model_vram_mib(peak, baseline)
    return limit is not None and used is not None and used > limit


def max_trials(new_model: bool, quick: bool) -> int:
    """The most trials one search can ask for."""
    return (17 if quick else 29) + (START_RETRIES if new_model else 0)


class _Pending(Exception):
    def __init__(self, step: Next) -> None:
        self.step = step


class _Replay:
    def __init__(self, fits: Callable[[Settings], bool | None],
                 trials: Sequence[Trial]) -> None:
        self.fits = fits
        self.trials = trials
        self.done: list[Trial] = []
        self.min_vram: float = MIN_FREE_VRAM_MIB
        self.min_ram: float = MIN_FREE_RAM_MIB
        self.current: Settings | None = None  # an existing model's own settings

    def usable(self, trial: Trial) -> bool:
        """May win or be built on: it worked and, unless it is what already
        runs today, kept both memory reserves and the owner's limit."""
        if not trial.ok or trial.score is None:
            return False
        return trial.settings == self.current or (
            not trial.over_limit
            and (trial.free_vram_mib is None or trial.free_vram_mib >= self.min_vram)
            and (trial.free_ram_mib is None or trial.free_ram_mib >= self.min_ram))

    def lower_reserves(self) -> None:
        """No tighter than what runs today: each reserve drops to the least the
        runs so far left free, if that is less."""
        self.min_vram = min([self.min_vram] + [t.free_vram_mib for t in self.done
                                               if t.free_vram_mib is not None])
        self.min_ram = min([self.min_ram] + [t.free_ram_mib for t in self.done
                                             if t.free_ram_mib is not None])

    def run(self, settings: Settings, stage: str, label: str) -> Trial:
        """The next stored trial; raises :class:`_Pending` when none is left."""
        if len(self.done) == len(self.trials):
            raise _Pending(Next(dict(settings), stage, label))
        trial = self.trials[len(self.done)]
        if trial.settings != settings:
            raise ValueError(f"stored trial {len(self.done) + 1} does not match the search: "
                             f"{trial.settings} != {settings}")
        self.done.append(trial)
        return trial

    def runs(self, settings: Settings) -> list[Trial]:
        return [t for t in self.done if t.settings == settings]

    def score(self, settings: Settings) -> float | None:
        """Median over the runs; None when not run or any run was unusable."""
        runs = self.runs(settings)
        if not runs or not all(self.usable(t) for t in runs):
            return None
        return statistics.median(t.score for t in runs)

    def try_once(self, settings: Settings, stage: str, label: str) -> bool:
        """Run settings that are new and not ruled out by the estimate. True
        when that cost a trial."""
        if self.runs(settings) or self.fits(settings) is False:
            return False
        self.run(settings, stage, label)
        return True

    def better(self, settings: Settings, best: Settings) -> Settings:
        score, best_score = self.score(settings), self.score(best)
        if score is None:
            return best
        return settings if best_score is None or score < best_score else best


def next_step(start: Mapping[str, Any], model: ModelShape, *, new_model: bool, quick: bool,
              fits: Callable[[Settings], bool | None],
              trials: Sequence[Trial]) -> Next | Verdict:
    """The next trial of a simple-mode search, or its verdict.

    ``start``: canonical settings, from ``build_start_point`` or the current
    llama-swap command (numbers may be strings). ``fits``: the memory estimate's
    answer, None when unknown; it must answer the same on every call of one
    search. ``trials``: the finished ones in run order. ValueError when they do
    not follow from the other inputs."""
    start = dict(start)
    for key in _INT_KEYS:
        if key in start:
            start[key] = int(start[key])
    if "spec_draft_p_min" in start:
        start["spec_draft_p_min"] = float(start["spec_draft_p_min"])
    if model.is_moe:
        start.setdefault("n_cpu_moe", 0)  # llama.cpp's default: no offload

    search = _Replay(fits, trials)
    try:
        base = _starting_point(search, start, model, new_model)
        if base is None:
            return Verdict("nothing_worked" if new_model else "start_failed", start)
        best = base
        if model.has_mtp:
            best = _mtp(search, best)
        if not quick:
            if model.is_moe:
                best = _offload(search, best, model.n_layers)
                best = _cache(search, best)
            best = _batch(search, best)
        return _final(search, base, new_model)
    except _Pending as pending:
        return pending.step


def _starting_point(search: _Replay, start: Settings, model: ModelShape,
                    new_model: bool) -> Settings | None:
    """Two usable runs of the start. A new MoE model that does not get there
    offloads more, in thirds of the remaining layers. An existing model's start
    only has to run, and may lower the memory reserves for the rest."""
    if not new_model:
        search.current = start
    candidates = [start]
    if new_model and model.is_moe:
        now = start["n_cpu_moe"]
        raised = [now + math.ceil((model.n_layers - now) * k / START_RETRIES)
                  for k in range(1, START_RETRIES + 1)]
        candidates += [{**start, "n_cpu_moe": v} for v in dict.fromkeys(raised) if v > now]
    for settings in candidates:
        if len(search.done) > START_RETRIES:  # no room left for two more runs
            break
        if new_model and search.fits(settings) is False:
            continue
        label = "starting point" if settings == start else "more CPU offload"
        if all(search.usable(search.run(settings, "start", label)) for _ in range(2)):
            if not new_model:
                search.lower_reserves()
            return settings
    return None


def _mtp(search: _Replay, best: Settings) -> Settings:
    """Tune MTP first, then compare it with none: untuned MTP can lose to "off"
    where tuned MTP wins."""
    spec_type = str(best.get("spec_type", "none"))
    on = best if _MTP in spec_type else {**best, "spec_type": _MTP}
    tuned = on
    for n_max in (2, 6):
        settings = {**on, "spec_draft_n_max": n_max}
        search.try_once(settings, "mtp", f"MTP n_max {n_max}")
        tuned = search.better(settings, tuned)
    if search.score(tuned) is not None:
        for p_min in (0.2, 0.4, 0.8):
            settings = {**tuned, "spec_draft_p_min": p_min}
            search.try_once(settings, "mtp", f"MTP p_min {p_min}")
            tuned = search.better(settings, tuned)
    best = search.better(tuned, best)
    if spec_type != "none":
        off = {k: v for k, v in best.items()
               if k != "spec_type" and not k.startswith("spec_draft")}
        search.try_once(off, "mtp", "MTP off")
        best = search.better(off, best)
    return best


def _offload(search: _Replay, best: Settings, n_layers: int) -> Settings:
    """Walk from the current value, keeping the step while a side is better."""
    step = max(1, n_layers // 4)
    used = 0
    while step and used < OFFLOAD_TRIALS:
        previous = best
        centre = min(best["n_cpu_moe"], n_layers)
        for side in (centre - step, centre + step):
            value = min(max(side, 0), n_layers)
            if value == centre or used >= OFFLOAD_TRIALS:
                continue
            settings = {**best, "n_cpu_moe": value}
            used += search.try_once(settings, "offload", f"CPU offload {value}")
            best = search.better(settings, best)
        if best is previous:
            step //= 2
    return best


def _cache(search: _Replay, best: Settings) -> Settings:
    size = best.get("moe_cache_mib", 0)
    for value in (size // 2, size * 2):
        if value:
            settings = {**best, "moe_cache_mib": value}
            search.try_once(settings, "cache", f"expert cache {value} MiB")
            best = search.better(settings, best)
    return best


def _batch(search: _Replay, best: Settings) -> Settings:
    for size in (512, 2048):
        settings = {**best, "n_batch": size, "n_ubatch": size}
        search.try_once(settings, "batch", f"batch {size}")
        best = search.better(settings, best)
    return best


def _final(search: _Replay, start: Settings, new_model: bool) -> Verdict:
    """Start, best and runner-up, alternating; an unusable run drops its entry."""
    tried: list[Settings] = []
    for trial in search.done:
        if trial.settings not in tried and search.score(trial.settings) is not None:
            tried.append(trial.settings)
    finalists = [start] + [s for s in sorted(tried, key=search.score)[:2] if s != start]
    scores: list[list[float] | None] = [[] for _ in finalists]
    for round_no in range(1, FINAL_RUNS + 1):
        for i, settings in enumerate(finalists):
            if scores[i] is None:
                continue
            trial = search.run(settings, "final", f"final run {round_no} of {FINAL_RUNS}")
            if search.usable(trial):
                scores[i].append(trial.score)
            else:
                scores[i] = None

    medians = [None if runs is None else statistics.median(runs) for runs in scores]
    start_score = medians[0]
    best_score, best = min(
        ((m, s) for m, s in zip(medians[1:], finalists[1:]) if m is not None),
        key=lambda pair: pair[0], default=(None, None))
    if start_score is None and not new_model:
        return Verdict("start_failed", start)
    if start_score is None and best is None:
        return Verdict("nothing_worked", start)

    spreads = []
    for settings in (start, best):
        runs = [t.score for t in search.runs(settings) if search.usable(t)] if settings else []
        if runs:
            spreads.append((max(runs) / min(runs) - 1) * 100)
    variation = max(spreads)
    gain = None
    if start_score is not None and best_score is not None:
        gain = (start_score / best_score - 1) * 100

    if new_model:
        kind = "use"
        take = start_score is None or (best_score is not None and best_score < start_score)
    else:
        take = gain is not None and gain > MIN_GAIN_PCT and gain > variation
        kind = "switch" if take else "keep"
    if not take:
        gain = 0.0
    return Verdict(kind, start, settings=best if take else start, start_score=start_score,
                   score=best_score if take else start_score, gain_pct=gain,
                   variation_pct=variation, best_settings=best, best_score=best_score)
