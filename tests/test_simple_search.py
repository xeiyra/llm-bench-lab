"""Simple mode search tests (plan-simple-mode phase 4).

Whole searches driven by invented speed functions: a "machine" turns the
settings the search asks for into a finished trial. Nothing is measured.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any, Callable

import pytest

from lbl.optimizer.simple_search import ModelShape, Next, Trial, Verdict, next_step

LAYERS = 40
DENSE = ModelShape(n_layers=LAYERS)
MOE = ModelShape(n_layers=LAYERS, is_moe=True)
MTP = ModelShape(n_layers=LAYERS, has_mtp=True)
BOTH = ModelShape(n_layers=LAYERS, is_moe=True, has_mtp=True)

DENSE_START: dict[str, Any] = {
    "n_gpu_layers": "all", "flash_attn": "on", "type_k": "q8_0", "type_v": "q8_0",
    "n_batch": 1024, "n_ubatch": 1024, "n_ctx": 65536,
}
MOE_START = {**DENSE_START, "n_cpu_moe": 10, "moe_cache_mib": 1024}
MTP_KEYS = {"spec_type": "draft-mtp", "spec_draft_n_max": 4, "spec_draft_p_min": 0.2}
MTP_START = {**DENSE_START, **MTP_KEYS}
BOTH_START = {**MOE_START, **MTP_KEYS}


def unknown(settings):
    return None


def trial(settings, score=10.0, *, ok=True, vram=2000, ram=8000):
    return Trial(dict(settings), ok, score if ok else None, vram, ram)


def flat(settings, _index):
    return trial(settings)


def drive(start, model, machine: Callable = flat, *, new=True, quick=False, fits=unknown):
    """Run a whole search; ``(steps, trials, verdict)``."""
    steps: list[Next] = []
    trials: list[Trial] = []
    while True:
        step = next_step(start, model, new_model=new, quick=quick, fits=fits, trials=trials)
        if isinstance(step, Verdict):
            return steps, trials, step
        steps.append(step)
        assert len(steps) <= 40, "the search does not end"
        assert step.settings.get("n_ctx") == start.get("n_ctx")
        for key in ("type_k", "type_v", "n_gpu_layers", "flash_attn"):
            assert step.settings.get(key) == start.get(key)
        if "spec_type" not in step.settings:
            assert not any(k.startswith("spec_draft") for k in step.settings)
        trials.append(machine(step.settings, len(trials)))


def labels(steps, stage):
    return [s.label for s in steps if s.stage == stage]


def test_new_model_runs_the_stages_in_plan_order():
    steps, _, verdict = drive(BOTH_START, BOTH)
    assert list(dict.fromkeys(s.stage for s in steps)) == [
        "start", "mtp", "offload", "cache", "batch", "final"]
    # p_min 0.2 is the starting value, so it is not tried again.
    assert labels(steps, "mtp") == ["MTP n_max 2", "MTP n_max 6", "MTP p_min 0.4",
                                    "MTP p_min 0.8", "MTP off"]
    assert [s.settings["moe_cache_mib"] for s in steps if s.stage == "cache"] == [512, 2048]
    assert [(s.settings["n_batch"], s.settings["n_ubatch"])
            for s in steps if s.stage == "batch"] == [(512, 512), (2048, 2048)]
    assert verdict.kind == "use"
    assert verdict.settings == BOTH_START  # everything ties: keep the start
    assert verdict.gain_pct == 0


def test_existing_model_with_strings_and_missing_keys():
    entry = {"n_ctx": "32768", "spec_type": "draft-mtp", "spec_draft_n_max": "2",
             "spec_draft_model": "/path/to/models/head.gguf", "n_batch": "512",
             "n_ubatch": "512"}
    steps, _, verdict = drive(entry, BOTH, new=False)
    off = next(s.settings for s in steps if s.label == "MTP off")
    assert not any(k.startswith("spec_") for k in off)
    assert "MTP n_max 2" not in labels(steps, "mtp")  # "2" is the current value
    assert labels(steps, "cache") == []  # no expert cache to halve or double
    assert labels(steps, "batch") == ["batch 2048"]
    assert steps[0].settings["n_cpu_moe"] == 0
    assert verdict.kind == "keep"
    assert verdict.settings == verdict.start_settings


def test_existing_model_without_mtp_tries_it_on():
    steps, _, _ = drive(DENSE_START, MTP, new=False, quick=True)
    assert labels(steps, "mtp") == ["MTP n_max 2", "MTP n_max 6", "MTP p_min 0.2",
                                    "MTP p_min 0.4", "MTP p_min 0.8"]
    assert steps[2].settings == {**DENSE_START, "spec_type": "draft-mtp", "spec_draft_n_max": 2}


def test_finds_the_best_offload_value():
    def machine(settings, _):
        return trial(settings, 10 + abs(settings["n_cpu_moe"] - 27))

    steps, _, verdict = drive(MOE_START, MOE, machine)
    assert len(labels(steps, "offload")) == 8
    assert verdict.settings["n_cpu_moe"] == 27
    assert verdict.gain_pct == pytest.approx((27 / 10 - 1) * 100)


def test_mtp_is_tuned_before_it_is_compared_with_off():
    # Live-found: MTP as it was set lost to "off", so its better p_min was never tried.
    def machine(settings, _):
        if "spec_type" not in settings:
            return trial(settings, 10)
        return trial(settings, 9 if settings["spec_draft_p_min"] == 0.4 else 20)

    steps, _, verdict = drive(MTP_START, MTP, machine)
    assert labels(steps, "mtp")[-1] == "MTP off"
    assert verdict.settings == {**MTP_START, "spec_draft_p_min": 0.4}


def test_mtp_off_wins_when_no_tuning_beats_it():
    def machine(settings, _):
        return trial(settings, 20 if "spec_type" in settings else 10)

    _, _, verdict = drive(MTP_START, MTP, machine)
    assert verdict.settings == DENSE_START


def test_dense_model_has_no_moe_stages_and_quick_skips_batch():
    steps, _, _ = drive(DENSE_START, DENSE)
    assert {s.stage for s in steps} == {"start", "batch", "final"}
    steps, _, _ = drive(BOTH_START, BOTH, quick=True)
    assert {s.stage for s in steps} == {"start", "mtp", "final"}


def needs_offload(least):
    def machine(settings, _):
        return trial(settings, ok=settings["n_cpu_moe"] >= least)

    return machine


def test_new_model_raises_offload_until_it_fits():
    steps, _, verdict = drive(MOE_START, MOE, needs_offload(35), quick=True)
    assert [s.settings["n_cpu_moe"] for s in steps if s.stage == "start"] == [10, 20, 30, 40, 40]
    assert verdict.kind == "use"
    assert verdict.settings["n_cpu_moe"] == 40


def test_new_model_gives_up_after_three_retries():
    steps, _, verdict = drive(MOE_START, MOE, needs_offload(99))
    assert len(steps) == 4
    assert verdict.kind == "nothing_worked"
    assert verdict.settings is None


def test_new_dense_model_that_fails_has_nothing_to_raise():
    steps, _, verdict = drive(DENSE_START, DENSE, lambda s, _: trial(s, ok=False))
    assert (len(steps), verdict.kind) == (1, "nothing_worked")


def test_estimate_rejections_cost_no_trial():
    def fits(settings):
        return settings["n_cpu_moe"] >= 30 and settings["n_batch"] != 2048

    steps, _, verdict = drive(MOE_START, MOE, fits=fits)
    assert all(fits(s.settings) for s in steps)
    assert verdict.kind == "use"
    steps, _, verdict = drive(MOE_START, MOE, fits=lambda s: False)
    assert (steps, verdict.kind) == ([], "nothing_worked")


def test_existing_start_that_fails_is_reported():
    steps, _, verdict = drive(MOE_START, MOE, lambda s, _: trial(s, ok=False), new=False)
    assert (len(steps), verdict.kind) == (1, "start_failed")


@pytest.mark.parametrize("memory, limit", [("vram", 200), ("ram", 700)])
def test_existing_start_under_a_limit_lowers_it_for_the_rest(memory, limit):
    seen = Counter()

    def machine(settings, _):
        size = settings["n_batch"]
        seen[size] += 1
        score, free = {1024: (10, limit), 512: (8, limit), 2048: (5, limit - 1)}[size]
        if size == 1024 and seen[size] > 2:
            free = 50  # the start is not dropped for memory in the final
        return trial(settings, score, **{memory: free})

    _, _, verdict = drive(DENSE_START, DENSE, machine, new=False)
    assert verdict.kind == "switch"
    assert verdict.settings["n_batch"] == 512  # 2048 is faster but tighter than today
    assert verdict.start_score == 10
    _, _, verdict = drive(DENSE_START, DENSE, lambda s, _: trial(s, **{memory: limit}))
    assert verdict.kind == "nothing_worked"  # a new model keeps the normal limits


@pytest.mark.parametrize("start, best", [(0, 37), (0, 40), (40, 0), (40, 3)])
def test_reaches_an_offload_optimum_far_from_the_start(start, best):
    def machine(settings, _):
        return trial(settings, 10 + abs(settings["n_cpu_moe"] - best))

    steps, _, verdict = drive({**MOE_START, "n_cpu_moe": start}, MOE, machine)
    values = [s.settings["n_cpu_moe"] for s in steps if s.stage == "offload"]
    assert len(values) == len(set(values)) <= 8
    assert verdict.settings["n_cpu_moe"] == best


def test_memory_limits_are_inclusive_and_missing_readings_pass():
    for reading in ({"vram": 512, "ram": 1024}, {"vram": None, "ram": None}):
        _, _, verdict = drive(DENSE_START, DENSE, lambda s, _: trial(s, **reading))
        assert verdict.kind == "use"


@pytest.mark.parametrize("broken", [{"ok": False}, {"vram": 100}, {"ram": 100}])
def test_failed_or_over_the_limit_never_wins(broken):
    def machine(settings, _):
        if settings["n_batch"] == 2048:
            return trial(settings, 1, **broken)  # fastest, but unusable
        return trial(settings)

    steps, _, verdict = drive(DENSE_START, DENSE, machine)
    assert verdict.settings == DENSE_START
    assert all(s.settings["n_batch"] != 2048 for s in steps if s.stage == "final")


def test_unusable_final_run_removes_the_candidate():
    seen = Counter()

    def machine(settings, _):
        size = settings["n_batch"]
        seen[size] += 1
        score = {1024: 10, 512: 5, 2048: 8}[size]
        # 512 wins the search, then breaks the limit in its second final run.
        return trial(settings, score, vram=100 if size == 512 and seen[size] == 3 else 2000)

    steps, _, verdict = drive(DENSE_START, DENSE, machine, new=False)
    assert [s.settings["n_batch"] for s in steps if s.stage == "final"] == [
        1024, 512, 2048, 1024, 512, 2048, 1024, 2048]
    assert verdict.kind == "switch"
    assert verdict.settings["n_batch"] == 2048


def batch_machine(other, start_scores=(10,)):
    """``other``: the score at batch 2048; the start cycles ``start_scores``."""
    seen = Counter()

    def machine(settings, _):
        size = settings["n_batch"]
        seen[size] += 1
        if size == 1024:
            return trial(settings, start_scores[(seen[size] - 1) % len(start_scores)])
        return trial(settings, other if size == 2048 else 20)

    return machine


@pytest.mark.parametrize("other, start_scores, kind", [
    (9.0, (10,), "switch"),
    (9.8, (10,), "keep"),  # 2%: under the 3% floor
    (9.0, (10, 11.5), "keep"),  # 11% gain, 15% between identical runs
])
def test_existing_model_switches_only_beyond_variation(other, start_scores, kind):
    _, _, verdict = drive(DENSE_START, DENSE, batch_machine(other, start_scores), new=False)
    assert verdict.kind == kind
    assert verdict.best_settings["n_batch"] == 2048
    assert verdict.best_score == other
    if kind == "switch":
        assert verdict.settings == verdict.best_settings
        assert (verdict.start_score, verdict.score) == (10, 9.0)
        assert verdict.gain_pct == pytest.approx(100 / 9)
        assert verdict.variation_pct == 0
    else:
        assert verdict.settings == DENSE_START
        assert (verdict.score, verdict.gain_pct) == (verdict.start_score, 0)


def test_new_model_takes_any_faster_setting():
    _, _, verdict = drive(DENSE_START, DENSE, batch_machine(9.99))
    assert verdict.kind == "use"
    assert verdict.settings["n_batch"] == 2048


def random_search(seed):
    """A repeatable random machine and estimate, with noise, failures and
    memory readings around the limits."""
    rng = random.Random(seed)
    model = ModelShape(rng.choice([1, 3, 8, 40, 97]), rng.random() < 0.7, rng.random() < 0.7)
    start = dict(MTP_START if model.has_mtp else DENSE_START)
    if model.is_moe:
        start.update(n_cpu_moe=rng.randrange(model.n_layers + 1), moe_cache_mib=1024)
    failures = rng.choice([0, 0.05, 0.3])

    def pick(settings):
        return random.Random(f"{seed} {sorted(settings.items())}")

    def machine(settings, index):
        base = pick(settings)
        noise = random.Random(f"{seed} {index}")
        return trial(settings, base.uniform(5, 20) * noise.uniform(0.98, 1.02),
                     ok=noise.random() >= failures,
                     vram=100 if noise.random() < failures else 2000,
                     ram=100 if base.random() < failures / 2 else 8000)

    def fits(settings):
        return pick(settings).choice([True, None, None, None, False])

    options = {"new": rng.random() < 0.5, "quick": rng.random() < 0.3, "fits": fits}
    return start, model, machine, options


def test_limits_and_safety_hold_over_random_searches():
    kinds = Counter()
    for seed in range(600):
        start, model, machine, options = random_search(seed)
        steps, trials, verdict = drive(start, model, machine, **options)
        kinds[verdict.kind] += 1

        stages = Counter(s.stage for s in steps)
        assert stages["start"] <= (5 if options["new"] else 2)
        for stage, limit in {"mtp": 6, "offload": 8, "cache": 2, "batch": 2, "final": 9}.items():
            assert stages[stage] <= limit
        total = 17 if options["quick"] else 29
        assert len(steps) <= total + (3 if options["new"] else 0)

        searched = [s.settings for s in steps if s.stage not in ("start", "final")]
        started = [s.settings for s in steps if s.stage == "start"]
        for i, settings in enumerate(searched):
            assert settings not in searched[:i] and settings not in started

        if verdict.settings is None:
            continue
        chosen = [t for t in trials if t.settings == verdict.settings]
        assert all(t.ok for t in chosen), f"seed {seed}"
        min_vram, min_ram = 512, 1024
        if not options["new"]:
            if verdict.settings == verdict.start_settings:
                continue
            today = [t for s, t in zip(steps, trials) if s.stage == "start"]
            min_vram = min(min_vram, *(t.free_vram_mib for t in today))
            min_ram = min(min_ram, *(t.free_ram_mib for t in today))
        assert all(t.free_vram_mib >= min_vram and t.free_ram_mib >= min_ram
                   for t in chosen), f"seed {seed}"
    assert set(kinds) == {"switch", "keep", "use", "start_failed", "nothing_worked"}


def test_replay_from_every_point_gives_the_same_answer():
    for seed in range(60):
        start, model, machine, options = random_search(seed)
        steps, trials, verdict = drive(start, model, machine, **options)
        for k in range(len(trials) + 1):
            again = next_step(start, model, new_model=options["new"], quick=options["quick"],
                              fits=options["fits"], trials=trials[:k])
            assert again == (steps[k] if k < len(steps) else verdict)


def test_stored_trials_that_do_not_match_are_rejected():
    with pytest.raises(ValueError, match="does not match"):
        next_step(DENSE_START, DENSE, new_model=True, quick=False, fits=unknown,
                  trials=[trial({**DENSE_START, "n_batch": 1})])
