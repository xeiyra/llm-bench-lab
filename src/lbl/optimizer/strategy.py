"""Grid + random strategies and the heuristic time estimate (SPEC §7.2,
plan-m4 deliverable 4).

Grid = Cartesian expansion of the space (:func:`lbl.optimizer.space.expand_space`),
invalid combos filtered by the validity registry at queue time, trial count +
time estimate shown in review. Random = seeded sampling of ``count`` distinct
configs, deduped. Bayesian (M5) is ask-tell driven (:mod:`lbl.optimizer.bayesian`):
the queue asks the study for one config at a time, so there is no upfront
expansion — :func:`build_configs` raises for it.

The time estimate is a documented UI heuristic (plan-m4 decision), not a
promise: load time + per-depth throughput/server work at pinned rates ×
repetitions, using the SPEC §5.7 depths and sampling pins.
"""

from __future__ import annotations

import random
from typing import Any

from ..benchmarks import agent_replay
from ..pins import BENCH_DEPTHS, N_GEN, N_PROMPT, SERVER_DEPTHS
from ..pins import REPETITIONS as REPS
from .space import expand_space, values_for

# Documented heuristic constants (plan-m4 decision); the SPEC §5.7 sampling
# pins (depths, pp, tg, reps) are imported from lbl.pins above.
LOAD_S = 45               # model load per trial
PP_TPS = 150              # assumed prompt-processing tok/s
TG_TPS = 25               # assumed generation tok/s
CONCURRENCY_S_PER_LEVEL = 30  # concurrency module, default level [1]


def build_configs(space: dict[str, Any], strategy: dict[str, Any] | None
                  ) -> list[dict[str, Any]]:
    """Strategy dispatch: grid -> Cartesian expansion; random -> seeded sample;
    bayesian and simple -> ValueError (asked one trial at a time, no upfront
    expansion, M5 / plan-simple-mode)."""
    kind = (strategy or {}).get("type", "grid")
    if kind == "grid":
        return expand_space(space)
    if kind == "random":
        count = int((strategy or {}).get("count") or 0)
        if count <= 0:
            raise ValueError("random strategy needs count > 0")
        return random_configs(space, count, (strategy or {}).get("seed"))
    if kind == "bayesian":
        raise ValueError(
            "bayesian strategy is ask-tell driven: the queue asks the study for "
            "one config per trial; there is no upfront config expansion"
        )
    if kind == "simple":
        raise ValueError("simple strategy picks each trial from the results; "
                         "there is no upfront config expansion")
    raise ValueError(f"unknown strategy {kind!r} (expected 'grid', 'random' or 'bayesian')")


def random_configs(space: dict[str, Any], count: int, seed: Any = None
                   ) -> list[dict[str, Any]]:
    """Seeded sampling of ``count`` distinct configs (deduped by value tuple).
    Raises ValueError when the space cannot yield ``count`` distinct configs."""
    rng = random.Random(seed)
    keys = sorted(space)
    pools = {key: values_for(space[key]) for key in keys}
    seen: set[tuple] = set()
    out: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = count * 50
    while len(out) < count:
        if attempts >= max_attempts:
            raise ValueError(
                f"cannot sample {count} distinct configs from this space "
                f"within {max_attempts} attempts"
            )
        attempts += 1
        combo = tuple(pools[key][rng.randrange(len(pools[key]))] for key in keys)
        if combo in seen:
            continue
        seen.add(combo)
        out.append(dict(zip(keys, combo)))
    return out


def estimate_trial_seconds(modules: list[str] | None, repetitions: int = 1,
                           n_ctx: int | None = None) -> float:
    """Heuristic seconds for one trial (documented constants above). ``n_ctx``
    shortens the agent replay's first prompt as the module itself does."""
    modules = modules or ["throughput"]
    seconds = LOAD_S
    if "agent_replay" in modules:
        prompt = agent_replay.FIRST_PROMPT_TOKENS
        if n_ctx:
            prompt = max(0, min(prompt, int(n_ctx) - agent_replay.CONTEXT_RESERVE_TOKENS))
        follow_ups = len(agent_replay.FOLLOW_UPS)
        seconds += ((prompt + follow_ups * agent_replay.FOLLOW_UP_TOKENS) / PP_TPS
                    + (1 + follow_ups) * agent_replay.MAX_ANSWER_TOKENS / TG_TPS)
    if any(module not in ("throughput", "agent_replay") for module in modules):
        # Server stage: each depth prompt (pp rate) + N_GEN tokens (tg rate),
        # REPS times, then the concurrency module at its default single level.
        for depth in SERVER_DEPTHS:
            seconds += REPS * (depth / PP_TPS + N_GEN / TG_TPS)
        seconds += CONCURRENCY_S_PER_LEVEL
    elif "agent_replay" not in modules:
        # Throughput-only: bench at every depth, pp N_PROMPT + tg N_GEN, REPS.
        for _depth in BENCH_DEPTHS:
            seconds += REPS * (N_PROMPT / PP_TPS + N_GEN / TG_TPS)
    return seconds * max(1, int(repetitions))


def estimate_experiment_seconds(config_count: int, modules: list[str] | None,
                                repetitions: int = 1,
                                n_ctx: int | None = None) -> float:
    """Heuristic total seconds for ``config_count`` trials (UI estimate)."""
    return (estimate_trial_seconds(modules, repetitions, n_ctx)
            * max(0, int(config_count)))