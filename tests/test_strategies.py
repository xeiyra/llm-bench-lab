"""Optimizer tests (plan-m4 A2): five space types with hand-computed values,
the grid cap, seeded random sampling, strategy dispatch and the pinned
heuristic time-estimate formula. Offline, no subprocesses."""

from __future__ import annotations

import pytest

from lbl.optimizer import (
    MAX_GRID_CONFIGS,
    build_configs,
    estimate_experiment_seconds,
    estimate_trial_seconds,
    expand_space,
    random_configs,
    values_for,
)
from lbl.optimizer.strategy import (
    BENCH_DEPTHS,
    CONCURRENCY_S_PER_LEVEL,
    LOAD_S,
    N_GEN,
    N_PROMPT,
    PP_TPS,
    REPS,
    SERVER_DEPTHS,
    TG_TPS,
)

# ------------------------------------------------------------- param types

def test_fixed():
    assert values_for({"type": "fixed", "value": 14}) == [14]
    assert values_for({"type": "fixed", "value": "all"}) == ["all"]
    with pytest.raises(ValueError, match="value"):
        values_for({"type": "fixed"})


def test_choice():
    assert values_for({"type": "choice", "values": [0, 8, 14]}) == [0, 8, 14]
    with pytest.raises(ValueError, match="values"):
        values_for({"type": "choice", "values": []})


def test_int_range_inclusive_of_hi():
    assert values_for({"type": "int_range", "lo": 0, "hi": 4, "step": 2}) == [0, 2, 4]
    assert values_for({"type": "int_range", "lo": 0, "hi": 4}) == [0, 1, 2, 3, 4]
    assert values_for({"type": "int_range", "lo": 5, "hi": 5}) == [5]
    with pytest.raises(ValueError, match="step"):
        values_for({"type": "int_range", "lo": 0, "hi": 4, "step": 0.5})
    with pytest.raises(ValueError, match="lo"):
        values_for({"type": "int_range", "lo": 4, "hi": 0})


def test_log_int_range():
    assert values_for({"type": "log_int_range", "lo": 1, "hi": 16, "factor": 2}) == \
        [1, 2, 4, 8, 16]
    # Int lo -> int values; factor stops past hi.
    assert values_for({"type": "log_int_range", "lo": 2, "hi": 10, "factor": 3}) == \
        [2, 6]
    # Non-int lo -> rounded floats.
    assert values_for({"type": "log_int_range", "lo": 0.5, "hi": 2.5, "factor": 2}) == \
        [0.5, 1.0, 2.0]
    with pytest.raises(ValueError, match="factor"):
        values_for({"type": "log_int_range", "lo": 1, "hi": 4, "factor": 1})
    with pytest.raises(ValueError, match="lo"):
        values_for({"type": "log_int_range", "lo": 0, "hi": 4, "factor": 2})


def test_float_range():
    assert values_for({"type": "float_range", "lo": 0.0, "hi": 0.2, "step": 0.1}) == \
        [0.0, 0.1, 0.2]
    # Inclusive hi, rounded to 6 dp (float step accumulation guard).
    assert values_for({"type": "float_range", "lo": 0.1, "hi": 0.3, "step": 0.1}) == \
        [0.1, 0.2, 0.3]
    with pytest.raises(ValueError, match="step"):
        values_for({"type": "float_range", "lo": 0.0, "hi": 1.0, "step": 0})


def test_unknown_type_and_bad_specs():
    with pytest.raises(ValueError, match="unknown"):
        values_for({"type": "tpe"})
    with pytest.raises(ValueError, match="object"):
        values_for("fixed")
    with pytest.raises(ValueError, match="lo"):
        values_for({"type": "int_range", "lo": 0})


# ---------------------------------------------------------- grid expansion

def test_expand_space_cartesian_sorted_keys():
    space = {
        "moe_cache_mib": {"type": "int_range", "lo": 0, "hi": 1024, "step": 1024},
        "n_cpu_moe": {"type": "choice", "values": [0, 8]},
    }
    configs = expand_space(space)
    # Sorted key order: moe_cache_mib varies fastest (itertools.product order).
    assert configs == [
        {"moe_cache_mib": 0, "n_cpu_moe": 0},
        {"moe_cache_mib": 0, "n_cpu_moe": 8},
        {"moe_cache_mib": 1024, "n_cpu_moe": 0},
        {"moe_cache_mib": 1024, "n_cpu_moe": 8},
    ]


def test_expand_space_cap():
    big = {"type": "int_range", "lo": 0, "hi": 100, "step": 1}  # 101 values
    with pytest.raises(ValueError, match="cap"):
        expand_space({"a": big, "b": big})  # 101*101 = 10201 > 10000
    # Exactly at the cap is fine.
    at_cap = {"type": "int_range", "lo": 0, "hi": 99, "step": 1}  # 100 values
    assert len(expand_space({"a": at_cap, "b": at_cap})) == MAX_GRID_CONFIGS == 10000
    with pytest.raises(ValueError, match="object"):
        expand_space([("a", big)])


# ---------------------------------------------------------- random strategy

def test_random_configs_seeded_and_deduped():
    space = {"n_cpu_moe": {"type": "choice", "values": [0, 8, 14]},
             "moe_cache_mib": {"type": "int_range", "lo": 0, "hi": 1024, "step": 1024}}
    first = random_configs(space, 5, seed=42)
    second = random_configs(space, 5, seed=42)
    assert first == second  # seeded determinism
    assert len(first) == 5
    combos = {tuple(sorted(c.items())) for c in first}
    assert len(combos) == 5  # distinct configs only


def test_random_configs_raises_when_space_too_small():
    space = {"a": {"type": "choice", "values": [0, 1]}}  # only 2 distinct configs
    with pytest.raises(ValueError, match="distinct"):
        random_configs(space, 200, seed=1)  # attempt cap = 200*50, still can't hit 200


# --------------------------------------------------------- strategy dispatch

def test_build_configs_dispatch():
    space = {"n_cpu_moe": {"type": "choice", "values": [0, 8]}}
    assert build_configs(space, {"type": "grid"}) == expand_space(space)
    random = build_configs(space, {"type": "random", "count": 2, "seed": 7})
    assert len(random) == 2
    with pytest.raises(ValueError, match="unknown strategy"):
        build_configs(space, {"type": "optuna"})
    with pytest.raises(ValueError, match="count"):
        build_configs(space, {"type": "random", "count": 0})


# ------------------------------------------------------ time estimate pins

def test_estimate_trial_seconds_throughput_only_hand_computed():
    # LOAD_S + REPS * len(BENCH_DEPTHS) * (N_PROMPT/PP_TPS + N_GEN/TG_TPS)
    expected = LOAD_S + REPS * len(BENCH_DEPTHS) * (N_PROMPT / PP_TPS + N_GEN / TG_TPS)
    assert estimate_trial_seconds(["throughput"]) == pytest.approx(expected)
    # Constant sanity (documented heuristic, SPEC §5.7 depths/pins).
    assert BENCH_DEPTHS == (0, 4096, 16384, 32768)
    assert SERVER_DEPTHS == (512, 2048, 8192, 32768)
    assert (REPS, N_PROMPT, N_GEN) == (3, 512, 128)
    assert (PP_TPS, TG_TPS, LOAD_S) == (150, 25, 45)


def test_estimate_trial_seconds_server_module_hand_computed():
    # LOAD_S + REPS * sum(depth/PP_TPS + N_GEN/TG_TPS over SERVER_DEPTHS)
    #           + CONCURRENCY_S_PER_LEVEL
    server_work = sum(depth / PP_TPS + N_GEN / TG_TPS for depth in SERVER_DEPTHS)
    expected = LOAD_S + REPS * server_work + CONCURRENCY_S_PER_LEVEL
    assert estimate_trial_seconds(["server_latency"]) == pytest.approx(expected)
    # Default modules = throughput-only.
    assert estimate_trial_seconds(None) == pytest.approx(
        estimate_trial_seconds(["throughput"]))


def test_estimate_trial_seconds_repetitions_scale():
    assert estimate_trial_seconds(["throughput"], repetitions=2) == pytest.approx(
        2 * estimate_trial_seconds(["throughput"]))


def test_estimate_experiment_seconds():
    per_trial = estimate_trial_seconds(["throughput"])
    assert estimate_experiment_seconds(30, ["throughput"]) == pytest.approx(30 * per_trial)
    assert estimate_experiment_seconds(0, ["throughput"]) == 0