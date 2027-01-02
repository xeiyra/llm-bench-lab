"""Beginner results hero (ui-redesign phase 3).

Everything ``/results`` renders for one experiment, assembled server-side
(SPEC §2.3: render-only routes, business logic in services). The ranking is
the shared ``rank_trials`` — the same source as the remeasure-top-K API and
the expert page's optimal panel — so the hero can never disagree with them
(plan phase 3: "promote the optimal panel"). The watch view polls the
existing ``GET /api/trials`` endpoint for progress; no new endpoint, and
nothing here imports the runner.

Metric and setting wording is orchestrator-owned plain language (plan
"routing insights": "Fastest answers", not "tg_tps maximize"); unknown keys
fall back to their raw name so the page never breaks on a new knob.

Experiments of the ``simple`` strategy (plan-simple-mode) have their
own view, :func:`simple_view`: progress while the search runs, then what to use.
"""

from __future__ import annotations

import statistics
from typing import Any

from ..benchmarks import metric_value, telemetry_values
from ..config import Config
from ..db.repo import (
    RESOURCE_SAMPLE_CAP,
    get_build,
    get_model,
    list_measurements,
    list_resource_samples,
    list_trials,
)
from ..optimizer import estimate_experiment_seconds, expand_space
from ..optimizer.simple_search import (
    MIN_FREE_RAM_MIB,
    MIN_FREE_VRAM_MIB,
    MIN_GAIN_PCT,
    max_trials,
    model_vram_mib,
)
from ..ranking import rank_trials
from ..taxonomy import RETRYABLE_FAILURE_REASONS, TERMINAL_FAIL_STATUSES, TERMINAL_STATUSES
from .export import export_for_trial
from .simple import paste_blocks

# Metric keys -> beginner wording.
METRIC_LABELS: dict[str, str] = {
    "tg_tps": "answer speed",
    "pp_tps": "prompt-reading speed",
}

# Config keys -> beginner wording; unknown keys fall back to the raw key.
SETTING_LABELS: dict[str, str] = {
    "n_batch": "Batch size",
    "n_gpu_layers": "GPU layers",
    "flash_attn": "Flash attention",
    "type_k": "Quality (key cache)",
    "type_v": "Quality (value cache)",
    "n_ctx": "Context length",
    "n_cpu_moe": "CPU MoE experts",
}

# Runner-level config keys that are not user-facing settings.
_HIDDEN_SETTINGS = ("device", "modules")

# Shown when an experiment has no objectives: the metric the wizard always
# measures, so a chart still has an axis.
FALLBACK_METRIC = "tg_tps"

# Trial stages that mean a trial is genuinely in flight (mid-run).
_IN_FLIGHT_STAGES = ("starting", "warmup", "running")


def metric_label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric)


def setting_label(key: str) -> str:
    return SETTING_LABELS.get(key, key)


def _setting_value(value: Any) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    return str(value)


def friendly_settings(config: dict[str, Any]) -> list[dict[str, str]]:
    """Trial config -> display rows ``{key, label, value}`` (render-only)."""
    return [
        {"key": key, "label": setting_label(key), "value": _setting_value(value)}
        for key, value in config.items()
        if key not in _HIDDEN_SETTINGS
    ]


def _planned_count(experiment: dict[str, Any]) -> int:
    """Grid trial count from the experiment's space (the progress denominator).
    0 when the space is empty or malformed; the caller falls back to the trial
    count."""
    space = experiment.get("space") or {}
    if not space:
        return 0
    try:
        return len(expand_space(space))
    except ValueError:
        return 0


def _hero_status(experiment: dict[str, Any], trials: list[dict[str, Any]],
                 queue_state: dict[str, Any] | None) -> tuple[str, str | None]:
    """Honest ``(status_label, note)`` for the hero.

    Never reports "still running" unless a trial is genuinely in flight, or the
    experiment is running with work still queued and the queue is not halted.
    A blocked (GPU busy), failed or merely-queued experiment must not claim to
    be running: this page is where a beginner sees run state and they have no
    other way to verify it (user-reported: the wizard said "running" while
    llama-swap held the GPU and nothing had started). ``queue_state`` is the
    queue's public ``state_dict()`` (plain data — this service never imports the
    runner), so a halted queue surfaces as "not running" instead of a lie. The
    all-failed note carries the first failure excerpt so the beginner sees the
    reason (e.g. which program holds the GPU) instead of guessing."""
    n = len(trials)
    statuses = [t["status"] for t in trials]
    completed = sum(1 for s in statuses if s == "completed")
    failed = sum(1 for s in statuses if s in TERMINAL_FAIL_STATUSES)
    in_flight = any(s in _IN_FLIGHT_STAGES for s in statuses)
    queued = any(s == "queued" for s in statuses)
    halted = bool(queue_state and queue_state.get("halted"))
    exp_status = experiment.get("status")

    if in_flight or (exp_status in ("running", "starting") and queued
                     and not halted):
        return "still running", None
    if exp_status == "cancelled":
        return "cancelled", "This experiment was cancelled — nothing is running."
    # Ground truth about the runs outranks the experiment's bookkeeping status:
    # a settled ("completed") or paused experiment whose every run failed must
    # still read "runs failed", not "finished". Cancelled stays cancelled (the
    # user stopped it deliberately).
    if n and completed == 0 and failed == n:
        note = "Every run failed, so nothing is running."
        excerpt = next((t["failure_excerpt"] for t in trials
                        if t["status"] in TERMINAL_FAIL_STATUSES
                        and t.get("failure_excerpt")), None)
        if excerpt:
            note = f"{note} Why: {excerpt}"
        return "runs failed", note
    if exp_status == "paused":
        return "paused", "This experiment is paused — nothing is running."
    if exp_status == "completed":
        return "finished", None
    if queued and halted:
        return "not running", ("The GPU is busy with another program, so your runs are "
                               "queued and waiting. Free the GPU to continue.")
    if queued:
        return "queued", None
    if completed:
        return "finished", None
    return "not running", None


def results_view(conn, experiment: dict[str, Any],
                 queue_state: dict[str, Any] | None = None) -> dict[str, Any]:
    """One experiment's results payload for the hero.

    ``best``: the first ranked entry with a value (single-objective) or the
    first stored-Pareto-front member (multi-objective); None when nothing is
    rankable yet (no completed trials, no objectives, or no front computed).
    ``rows``: every ranked trial with its config, friendly settings and each
    objective's measured value + label. ``progress``: completed vs planned.
    ``chart``: the compare-bars inputs (trials that measured the primary
    metric) for the one chart on the page. ``status_label``/``status_note``:
    the honest run state (never "running" unless something is); ``watch``:
    whether the page should poll for progress; ``watch_statuses``: the sorted
    trial statuses the poll compares against, so any status change reloads the
    server-rendered hero.
    """
    objectives = experiment.get("objectives") or []
    ranked = rank_trials(conn, experiment)
    trials = {int(t["id"]): t
              for t in list_trials(conn, experiment_id=int(experiment["id"]))}
    completed = sum(1 for t in trials.values() if t["status"] == "completed")
    planned = _planned_count(experiment) or len(trials)
    status_label, status_note = _hero_status(
        experiment, list(trials.values()), queue_state)
    # Beginner retry affordance: show it only when resume would actually do
    # something — retryable failed/cancelled trials exist, or queued trials are
    # blocked by a halted/paused queue — and nothing is running. Mirrors
    # queue.resume_experiment's retryable set (taxonomy.RETRYABLE_FAILURE_REASONS)
    # so the button and the endpoint cannot disagree.
    has_retryable = any(
        t["status"] == "cancelled"
        or (t["status"] == "failed"
            and t["failure_reason"] in RETRYABLE_FAILURE_REASONS)
        for t in trials.values())
    queued_trials = any(t["status"] == "queued" for t in trials.values())
    queue_halted = bool(queue_state and queue_state.get("halted"))
    queue_paused = bool(queue_state and queue_state.get("paused"))
    can_retry = (bool(trials) and status_label != "still running"
                 and (has_retryable or (queued_trials and (queue_halted or queue_paused))))

    primary_metric = (objectives[0].get("metric") if objectives else None) or FALLBACK_METRIC

    rows: list[dict[str, Any]] = []
    for entry in ranked:
        trial = trials.get(entry["trial_id"])
        if trial is None:
            continue
        measurements = list_measurements(conn, entry["trial_id"])
        values = {obj.get("metric"): metric_value(measurements, obj.get("metric"))
                  for obj in objectives}
        rows.append({
            "trial_id": entry["trial_id"],
            "value": entry["value"],
            "pareto": entry["pareto"],
            "config": trial.get("config") or {},
            "settings": friendly_settings(trial.get("config") or {}),
            "values": values,
            "value_labels": [
                {"metric": obj.get("metric"), "label": metric_label(obj.get("metric")),
                 "value": values.get(obj.get("metric"))}
                for obj in objectives
            ],
        })

    best = next((row for row in rows if row["value"] is not None or row["pareto"]),
                None)

    # Phase 4 (ui-redesign "copy-command/export"): the launch
    # command for the best trial, rendered server-side through the same export
    # service as GET /api/export/{id}. None when the trial has no build or the
    # export fails — the template then hides the command block. shell|json|env
    # only; csv|md are not implemented (plan finding :265).
    launch_command = None
    if best is not None:
        try:
            launch_command = export_for_trial(conn, best["trial_id"], "shell")["content"]
        except (KeyError, ValueError):
            launch_command = None

    return {
        "experiment": experiment,
        "objectives": objectives,
        "primary_metric": primary_metric,
        "metric_label": metric_label(primary_metric),
        "rows": rows,
        "best": best,
        "launch_command": launch_command,
        "progress": {"completed": completed, "planned": planned},
        "status_label": status_label,
        "status_note": status_note,
        "can_retry": can_retry,
        "watch": status_label in ("still running", "queued"),
        # The watch poll embeds this sorted status list and reloads the page
        # when ANY trial's status changes — keying the reload off the completed
        # count alone left the hero stale when retried runs failed (user-
        # reported). Plain statuses, so the poll needs no taxonomy knowledge.
        "watch_statuses": sorted(t["status"] for t in trials.values()),
        "chart": {
            "trial_ids": [row["trial_id"] for row in rows
                          if row["values"].get(primary_metric) is not None],
            "metric": primary_metric,
        },
    }

# ------------------------------------------------------------------ simple mode

SIMPLE_LABELS: dict[str, str] = {
    "n_ctx": "Context size (tokens the model keeps in mind)",
    "n_gpu_layers": "Model layers on the graphics card",
    "flash_attn": "Flash attention (faster reading of earlier text)",
    "type_k": "Cache quality, keys",
    "type_v": "Cache quality, values",
    "n_batch": "Batch size (text handled in one go)",
    "n_ubatch": "Small batch size (ubatch)",
    "n_cpu_moe": "Expert layers kept in normal memory",
    "moe_cache_mib": "Expert cache on the graphics card (MiB)",
    "spec_type": "Guessing ahead (speculative decoding)",
    "spec_draft_n_max": "Most words guessed ahead",
    "spec_draft_p_min": "How sure a guess must be",
    "spec_draft_model": "Helper model file for guessing",
    "parallel": "Conversations at once",
    "fit": "Automatic fitting into memory",
    "extra_args": "Other options (passed on unchanged)",
}

# What the search is doing, by the stage of the trial it asked for last.
STAGES: dict[str, str] = {
    "start": "Measuring the starting settings",
    "mtp": "Trying how the model guesses ahead (MTP, a small helper that predicts the "
           "next words so answers come faster)",
    "offload": "Trying how much of the model stays in normal memory (this kind of model "
               "has many parts, called experts, and uses only a few at a time)",
    "cache": "Trying the size of the expert cache",
    "batch": "Trying the batch size",
    "final": "Running the best ones again, to be sure",
}


def duration(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    if minutes >= 90:
        return f"{minutes / 60:.1f} hours"
    return f"{minutes} minute{'' if minutes == 1 else 's'}"


def _settings_of(trial: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in (trial.get("config") or {}).items() if k not in _HIDDEN_SETTINGS}


def _runs(conn, trials: list[dict[str, Any]], vram_total: float | None
          ) -> list[dict[str, Any]]:
    """The finished runs with their speeds and lowest free memory."""
    out = []
    for trial in trials:
        if trial["status"] != "completed":
            continue
        measured = list_measurements(conn, int(trial["id"]))
        memory = telemetry_values(list_resource_samples(
            conn, int(trial["id"]), limit=RESOURCE_SAMPLE_CAP))
        peak = memory.get("vram_peak_mb")
        out.append({
            "settings": _settings_of(trial),
            **{m: metric_value(measured, m) for m in ("step_s", "tg_tps", "pp_tps")},
            "free_vram": None if peak is None or vram_total is None else vram_total - peak,
            "free_ram": memory.get("ram_min_available_mb"),
            "used_vram": model_vram_mib(peak, trial.get("vram_baseline_mb")),
        })
    return out


def _side(runs: list[dict[str, Any]]) -> dict[str, str]:
    """Display values of one group of identical runs: median speeds, least free
    memory."""
    def value(key: str, pick, text: str, unit: float = 1) -> str:
        values = [run[key] for run in runs if run[key] is not None]
        return text.format(pick(values) / unit) if values else "—"

    return {
        "step_s": value("step_s", statistics.median, "{:.1f} s"),
        "tg_tps": value("tg_tps", statistics.median, "{:.1f} tokens/s"),
        "pp_tps": value("pp_tps", statistics.median, "{:.0f} tokens/s"),
        "free_vram": value("free_vram", min, "{:.1f} GB", 1024),
        "free_ram": value("free_ram", min, "{:.1f} GB", 1024),
        "used_vram": value("used_vram", max, "{:.1f} GB", 1024),
    }


def _final_side(runs: list[dict[str, Any]], settings: dict[str, Any]) -> dict[str, str]:
    return _side([run for run in runs if run["settings"] == settings][-3:])


def _best_so_far(runs: list[dict[str, Any]], limit: float | None = None
                 ) -> dict[str, str] | None:
    """The fastest run that kept the limit and the memory reserves (the first one, the
    starting point, sets them no tighter than itself)."""
    if not runs:
        return None
    first = runs[0]
    min_vram = min(MIN_FREE_VRAM_MIB, *([first["free_vram"]] if first["free_vram"]
                                        is not None else [MIN_FREE_VRAM_MIB]))
    min_ram = min(MIN_FREE_RAM_MIB, *([first["free_ram"]] if first["free_ram"]
                                      is not None else [MIN_FREE_RAM_MIB]))
    usable = [r for r in runs if r["step_s"] is not None
              and (limit is None or r["used_vram"] is None or r["used_vram"] <= limit)
              and (r is first or ((r["free_vram"] is None or r["free_vram"] >= min_vram)
                                  and (r["free_ram"] is None or r["free_ram"] >= min_ram)))]
    if not usable:
        return None
    best = min(usable, key=lambda r: r["step_s"])
    return _side([r for r in runs if r["settings"] == best["settings"]])


def _setting_rows(columns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per setting across the columns' settings; ``changed`` marks rows
    where they differ."""
    keys = list(dict.fromkeys(key for settings in columns for key in settings))
    rows = []
    for key in keys:
        values = []
        for settings in columns:
            value = settings.get(key)
            if value is None:
                values.append("not set")
            elif isinstance(value, list):
                values.append(" ".join(str(v) for v in value))
            else:
                values.append(_setting_value(value))
        rows.append({"label": SIMPLE_LABELS.get(key, key), "values": values,
                     "changed": len(set(values)) > 1})
    return rows


def _outcome(verdict: dict[str, Any], new_model: bool, swap_file: str | None, *,
             quick: bool, compared: bool) -> dict[str, Any]:
    """Headline, explanation, what to do next and the compared columns.
    ``compared``: settings other than the starting ones were tried."""
    kind = verdict["kind"]
    start, chosen = verdict["start_settings"], verdict.get("settings")
    gain = verdict.get("gain_pct")
    if kind == "start_failed":
        return {"title": "Your current settings did not run",
                "message": "We could not measure the settings you use now, so there is "
                           "nothing to compare others with.",
                "next": "Start this model the way you normally do and see that it answers. "
                        "If it does, something else was probably using the graphics card or "
                        "the memory: close it and measure again. If it does not, fix the "
                        "entry first.",
                "columns": []}
    if kind == "nothing_worked":
        return {"title": "Nothing worked",
                "message": "The model did not run with any of the settings we tried, or "
                           "needed more memory than it may use.",
                "next": "Choose a smaller context size, or q4_0 under Options (it needs less "
                        "memory), or a smaller model file. Close other programs that use the "
                        "graphics card. Then measure again.",
                "columns": []}
    columns = [("Starting settings" if new_model else "What you run now", start)]
    only = ("Quick has no other settings to try for this model" if quick
            else "No other settings fit in the memory they may use")
    if kind == "use":
        title = "Use these settings"
        if not compared:
            message = (f"{only}, so these are the starting settings."
                       + (" Full may find faster ones." if quick else ""))
        elif chosen == start:
            message = ("The starting settings were already the fastest, or nothing was "
                       "faster than them.")
        elif gain is None:
            message = "The starting settings did not keep running; these did."
        else:
            message = f"{gain:.0f}% faster per step than the starting settings."
        if chosen != start:
            columns.append(("Use these", chosen))
        else:  # one column is enough
            columns = [("Use these", chosen)]
        then = ("Copy the command below to start the model."
                + (" To use it through llama-swap, put the entry into your config file."
                   if swap_file else ""))
    elif kind == "switch":
        title = f"Switch: {gain:.0f}% faster per step"
        message = "These settings were clearly faster than what you run now."
        columns.append(("New settings", chosen))
        then = (f"Replace this model's entry in {swap_file} with the one below, then let "
                "llama-swap reload." if swap_file
                else "Start the model with the command below instead.")
    elif not compared:
        title = "Only your current settings were measured"
        message = f"{only}, so there was nothing to compare them with."
        then = ("Measure again with Full to see whether something is faster." if quick
                else "Keep your current settings.")
    else:
        title = "Keep your current settings"
        best = verdict.get("best_settings")
        noise = max(MIN_GAIN_PCT, verdict.get("variation_pct") or 0)
        message = (f"Nothing we tried was more than {noise:.0f}% faster. Differences that "
                   "small are within what the same settings vary from run to run.")
        if best is not None and best != start:
            columns.append(("Best other settings", best))
        then = "There is nothing to change to make it faster."
    return {"title": title, "message": message, "next": then, "columns": columns}


def simple_view(conn, config: Config, experiment: dict[str, Any],
                queue_state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Everything the page of one ``simple`` experiment shows. Says "measuring"
    only while something can actually run."""
    strategy = experiment.get("strategy") or {}
    info = strategy.get("info") or {}
    new_model = bool(strategy.get("new_model"))
    verdict = strategy.get("verdict")
    dropped = set(strategy.get("dropped_trials") or [])
    trials = list_trials(conn, experiment_id=int(experiment["id"]))
    runs = _runs(conn, trials, strategy.get("vram_total_mb"))
    status = experiment.get("status")
    halted = bool(queue_state and queue_state.get("halted"))
    queue_paused = bool(queue_state and queue_state.get("paused"))
    counted = [t for t in trials if t["status"] in TERMINAL_STATUSES
               and int(t["id"]) not in dropped
               and t["failure_reason"] not in RETRYABLE_FAILURE_REASONS]
    excerpts = [t["failure_excerpt"] for t in trials
                if t["status"] in TERMINAL_FAIL_STATUSES and t.get("failure_excerpt")]
    view: dict[str, Any] = {
        "experiment": experiment, "new_model": new_model, "note": None, "can_retry": False,
        "can_start": False, "watch": False, "progress": None, "best": None,
        "outcome": None, "paste": None, "excerpt": None,
        "again": "/start?question=" + ("new" if new_model else "current"),
        "watch_statuses": sorted(t["status"] for t in trials),
        "vram_limit": (f"{strategy['vram_limit_mb'] / 1024:.1f} GB"
                       if strategy.get("vram_limit_mb") else None),
    }

    if verdict:
        if verdict.get("settings") is None:
            view["excerpt"] = excerpts[-1] if excerpts else None
        else:
            view["paste"] = paste_blocks(
                config, experiment, get_build(conn, experiment["build_id"]),
                get_model(conn, experiment["model_ids"][0]), verdict["settings"],
                verdict["start_settings"])
        tried = [_settings_of(trial) for trial in trials]
        outcome = _outcome(verdict, new_model, (view["paste"] or {}).get("path"),
                           quick=bool(strategy.get("quick")),
                           compared=any(settings != tried[0] for settings in tried))
        columns = outcome.pop("columns")
        outcome["kind"] = verdict["kind"]
        outcome["titles"] = [title for title, _settings in columns]
        outcome["speeds"] = [_final_side(runs, settings) for _title, settings in columns]
        outcome["settings"] = _setting_rows([settings for _title, settings in columns])
        view.update(status_label="finished", outcome=outcome)
        return view

    if status == "cancelled":
        view.update(status_label="stopped",
                    note="This measurement was stopped. Nothing is running.")
    elif status == "created":
        view.update(status_label="not started", can_start=True,
                    note="This measurement has not been started.")
    elif experiment.get("error"):
        view.update(status_label="stopped by an error", can_retry=True,
                    note="Something went wrong and the measurement stopped.",
                    excerpt=experiment["error"])
    elif status == "paused" or queue_paused:
        view.update(status_label="paused", can_retry=True,
                    note="The measurement is paused. Nothing is running.")
    elif status == "running" and halted:
        view.update(status_label="waiting for the graphics card", can_retry=True,
                    note="Another program is using the graphics card, for example "
                         "llama-swap or another llama-server. Stop it, then press "
                         "“Try again”. What was measured so far is kept.",
                    excerpt=excerpts[-1] if excerpts else None)
    elif status == "running":
        view.update(status_label="measuring", watch=True)
    else:
        view.update(status_label="not running", note="Nothing is running.")

    model = strategy.get("model") or {}
    stages = ["start"]
    if model.get("has_mtp"):
        stages.append("mtp")
    if not strategy.get("quick"):
        stages += (["offload", "cache"] if model.get("is_moe") else []) + ["batch"]
    stages.append("final")
    now = strategy.get("now") or "start"
    most = max_trials(new_model, bool(strategy.get("quick")))
    left = estimate_experiment_seconds(
        max(0, most - len(counted)), list(experiment.get("modules") or []), 1,
        info.get("n_ctx"))
    view["progress"] = {
        "step": stages.index(now) + 1 if now in stages else 1, "steps": len(stages),
        "doing": STAGES.get(now, ""), "done": len(counted), "most": most,
        "left": duration(left),
    }
    view["best"] = _best_so_far(runs, strategy.get("vram_limit_mb"))
    return view
