"""Beginner UI phase 3: the results hero at ``/results`` + services/results.py
(ui-redesign).

Offline through TestClient with an injected tmp data_dir, seeded via the same
m2_support helpers as tests/test_charts.py. No runner, GPU or network. The hero
must agree with the shared ranking (``rank_trials``), so the best-trial test
compares the service's ``best`` against ``rank_trials`` directly.

The honest run-state tests (user-reported bug: the page claimed "still running"
while llama-swap held the GPU and nothing had started) pin ``_hero_status``
through ``results_view`` deterministically, plus one route-level proof on
terminal (failed) trials — the test worker can never race those.
"""

import asyncio
import html
import re
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from lbl.config import Config
from lbl.core import hostos
from lbl.db import connect
from lbl.db.repo import (
    create_experiment,
    get_experiment,
    insert_measurement,
    insert_trial,
    list_trials,
    update_experiment,
    update_trial,
)
from lbl.main import create_app
from lbl.ranking import rank_trials
from lbl.services.llamaswap import expand_cmd, split_command
from lbl.services.results import results_view
from m2_support import seed_env
from simple_support import create, database, make_env, searched
from test_simple_queue import SearchRunner, new_queue, speed, until


def make_client(env):
    return TestClient(create_app(env["config"]))


def seed_results_env(tmp_path, *, objectives=None, values=(12.0, 18.5, 15.0)):
    """Experiment over a 3-config grid + 3 completed trials with tg_tps values.

    The newest experiment (seed_env's "m2-test" comes first), so a bare
    ``GET /results`` defaults to this one."""
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        experiment_id = create_experiment(conn, {
            "name": "wizard experiment",
            "model_ids": [env["model_id"]],
            "build_id": env["build_id"],
            "modules": ["throughput"],
            "devices": ["ROCm0"],
            "space": {"flash_attn": {"type": "fixed", "value": "on"},
                      "n_batch": {"type": "choice", "values": [1024, 2048, 4096]}},
            "strategy": {"type": "grid"},
            "objectives": objectives if objectives is not None
                          else [{"metric": "tg_tps", "direction": "maximize"}],
        })
        trial_ids = []
        for n_batch in [1024, 2048, 4096]:
            trial_ids.append(insert_trial(conn, {
                "experiment_id": experiment_id, "model_id": env["model_id"],
                "status": "completed",
                "config": {"device": "ROCm0", "modules": ["throughput"],
                           "flash_attn": True, "n_batch": n_batch},
            }))
        for trial_id, value in zip(trial_ids, values):
            insert_measurement(conn, {
                "trial_id": trial_id, "module": "throughput", "metric": "tg_tps",
                "context_depth": 4096, "unit": "t/s", "samples": [value],
                "samples_source": "raw", "n": 1, "mean": value, "median": value,
                "stddev": None, "min": value, "max": value,
            })
    finally:
        conn.close()
    return env, experiment_id, trial_ids


def test_results_empty_state(tmp_path):
    client = TestClient(create_app(Config(data_dir=tmp_path)))
    response = client.get("/results")
    assert response.status_code == 200
    assert "Nothing to show yet" in response.text


def test_results_hero_shows_best(tmp_path):
    env, experiment_id, trial_ids = seed_results_env(tmp_path)
    response = make_client(env).get("/results")
    assert response.status_code == 200
    # Best trial = highest tg_tps (18.5, n_batch 2048 = trial_ids[1]).
    assert "18.5" in response.text
    assert "answer speed" in response.text  # plain-language metric label
    assert "Batch size" in response.text  # friendly setting label
    assert "3 of 3 settings done" in response.text  # progress: grid count
    assert "compare-bars" in response.text  # the one chart
    assert "/ui/experiments/" in response.text  # expert-details bridge


def test_results_explicit_id_and_unknown_404(tmp_path):
    env, experiment_id, _ = seed_results_env(tmp_path)
    client = make_client(env)
    assert client.get("/results", params={"experiment_id": experiment_id}).status_code == 200
    assert client.get("/results", params={"experiment_id": 9999}).status_code == 404


def test_results_best_matches_shared_ranking(tmp_path):
    """The hero's best trial must be rank_trials' first rankable entry."""
    env, experiment_id, trial_ids = seed_results_env(tmp_path)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        experiment = get_experiment(conn, experiment_id)
        view = results_view(conn, experiment)
        ranked = rank_trials(conn, experiment)
    finally:
        conn.close()
    assert view["best"]["trial_id"] == ranked[0]["trial_id"] == trial_ids[1]
    assert view["best"]["value"] == 18.5
    assert view["progress"] == {"completed": 3, "planned": 3}


def test_results_multi_objective_front_wins(tmp_path):
    """Multi-objective: the stored Pareto front member is the hero, whatever
    the raw values say (front-first ordering, ranking.py)."""
    env, experiment_id, trial_ids = seed_results_env(
        tmp_path,
        objectives=[{"metric": "tg_tps", "direction": "maximize"},
                    {"metric": "pp_tps", "direction": "maximize"}],
    )
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        # The front is stored on the experiment (bayesian.py:374 does the same
        # via update_experiment); trials must exist first.
        update_experiment(conn, experiment_id, {"pareto": [trial_ids[0]]})
        experiment = get_experiment(conn, experiment_id)
        view = results_view(conn, experiment)
    finally:
        conn.close()
    assert view["best"]["trial_id"] == trial_ids[0]
    assert view["best"]["pareto"] is True


def seed_status_env(tmp_path, *, exp_status="created", trial_statuses=("queued",),
                    failure_excerpt=None, failure_reason="precondition_failed"):
    """One experiment with trials in explicit statuses (no measurements).

    Deterministic shapes for the honest run-state tests: no app, no worker.
    ``failure_excerpt`` is stamped on every failed trial (the reason a beginner
    needs to see); ``failure_reason`` defaults to the retryable
    precondition_failed."""
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        experiment_id = create_experiment(conn, {
            "name": "status experiment",
            "model_ids": [env["model_id"]],
            "build_id": env["build_id"],
            "modules": ["throughput"],
            "devices": ["ROCm0"],
            "space": {"flash_attn": {"type": "fixed", "value": "on"},
                      "n_batch": {"type": "choice", "values": [1024, 2048, 4096]}},
            "strategy": {"type": "grid"},
            "objectives": [{"metric": "tg_tps", "direction": "maximize"}],
        })
        for status in trial_statuses:
            insert_trial(conn, {
                "experiment_id": experiment_id, "model_id": env["model_id"],
                "status": status,
                "failure_reason": failure_reason if status == "failed" else None,
                "failure_excerpt": failure_excerpt if status == "failed" else None,
                "config": {"device": "ROCm0", "modules": ["throughput"],
                           "flash_attn": True, "n_batch": 1024},
            })
        if exp_status != "created":
            update_experiment(conn, experiment_id, {"status": exp_status})
        experiment = get_experiment(conn, experiment_id)
    finally:
        conn.close()
    return env, experiment


def test_hero_status_halted_queue_never_claims_running(tmp_path):
    """User-reported bug: /results said "still running" while the queue was
    halted (llama-swap held the GPU) and no trial had started. A halted queue
    must surface as "not running" with the reason — never "still running"."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="created",
        trial_statuses=("queued", "queued", "queued"))
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": True})
    finally:
        conn.close()
    assert view["status_label"] == "not running"
    assert view["status_label"] != "still running"  # the old lie, pinned out
    assert "GPU is busy" in view["status_note"]
    assert view["watch"] is False  # nothing to poll: the queue is blocked


def test_hero_status_all_failed_runs_with_reason(tmp_path):
    """Exp-37 shape: experiment stuck "running", every trial failed on the
    llama-swap precondition. The hero must say so — and say why."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="running",
        trial_statuses=("failed", "failed", "failed"),
        failure_excerpt="2 process(es) hold the device; first: PID 345747 (llama-swap)")
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": True})
    finally:
        conn.close()
    assert view["status_label"] == "runs failed"
    assert "nothing is running" in view["status_note"]
    assert "llama-swap" in view["status_note"]  # the excerpt reaches the note
    assert view["watch"] is False


def test_hero_status_in_flight_trials_still_running(tmp_path):
    """A genuinely in-flight trial is the one case "still running" is honest."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="running",
        trial_statuses=("running", "queued", "queued"))
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": False})
    finally:
        conn.close()
    assert view["status_label"] == "still running"
    assert view["watch"] is True


def test_hero_status_queued_not_halted_is_running(tmp_path):
    """Queued with a live (not halted) worker: the worker will dequeue, so
    "still running" is honest here."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="running", trial_statuses=("queued",))
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": False})
    finally:
        conn.close()
    assert view["status_label"] == "still running"


def test_results_page_never_claims_running_when_nothing_runs(tmp_path):
    """Route-level proof: a created experiment whose trials all failed must
    not render "still running" — pre-fix the template keyed that purely off
    progress (0 of 3), so this exact shape lied. Failed trials are terminal,
    so the test worker can never race them."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="created", trial_statuses=("failed",),
        failure_excerpt="2 process(es) hold the device")
    response = make_client(env).get("/results",
                                    params={"experiment_id": experiment["id"]})
    assert response.status_code == 200
    assert "still running" not in response.text
    assert "runs failed" in response.text
    assert "nothing is running" in response.text


def test_hero_status_settled_completed_all_failed_reads_runs_failed(tmp_path):
    """Reorder pin: a settled ("completed") experiment whose every run failed
    must read "runs failed", not "finished" — ground truth about the runs
    outranks the bookkeeping status."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="completed",
        trial_statuses=("failed", "failed"),
        failure_excerpt="2 process(es) hold the device")
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": True})
    finally:
        conn.close()
    assert view["status_label"] == "runs failed"
    assert view["status_label"] != "finished"  # the old ordering, pinned out


def test_hero_status_paused_all_failed_reads_runs_failed(tmp_path):
    """Same reorder for a paused experiment: "runs failed", not "paused"."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="paused", trial_statuses=("failed",))
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": True})
    finally:
        conn.close()
    assert view["status_label"] == "runs failed"


def test_hero_status_cancelled_wins_over_all_failed(tmp_path):
    """Cancelled is deliberate user intent: it stays "cancelled" even when
    every run failed (the reorder must not steal it)."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="cancelled", trial_statuses=("failed", "failed"))
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": True})
    finally:
        conn.close()
    assert view["status_label"] == "cancelled"


def test_can_retry_true_for_retryable_failure(tmp_path):
    """Exp-38 shape: precondition-failed trials + halted queue → the retry
    button shows (resume would re-queue them once the GPU is free)."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="completed",
        trial_statuses=("failed", "failed"),
        failure_excerpt="2 process(es) hold the device")
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": True})
    finally:
        conn.close()
    assert view["can_retry"] is True


def test_can_retry_true_for_queued_blocked_by_halted_queue(tmp_path):
    """Queued trials + halted queue: nothing ran yet, but resume unblocks
    them — the button shows."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="created", trial_statuses=("queued", "queued"))
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": True})
    finally:
        conn.close()
    assert view["can_retry"] is True


def test_can_retry_false_while_running(tmp_path):
    """Genuinely in flight: retrying mid-run is meaningless — no button."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="running",
        trial_statuses=("running", "queued", "queued"))
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": False})
    finally:
        conn.close()
    assert view["status_label"] == "still running"
    assert view["can_retry"] is False


def test_can_retry_false_for_config_failures(tmp_path):
    """oom etc. need a config fix, not a retry: resume would leave them
    failed, so the button must not promise a retry."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="completed",
        trial_statuses=("failed", "failed"), failure_reason="oom")
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": True})
    finally:
        conn.close()
    assert view["status_label"] == "runs failed"
    assert view["can_retry"] is False


def test_can_retry_false_when_finished(tmp_path):
    """All trials completed: nothing to retry."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="completed", trial_statuses=("completed",))
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": False})
    finally:
        conn.close()
    assert view["status_label"] == "finished"
    assert view["can_retry"] is False


def test_results_retry_button_renders_for_failed_trials(tmp_path):
    """Route-level proof: the retry button (and its resume endpoint) renders
    when can_retry is true. Failed trials are terminal, so the test worker
    can never race them."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="completed", trial_statuses=("failed",),
        failure_excerpt="2 process(es) hold the device")
    response = make_client(env).get("/results",
                                    params={"experiment_id": experiment["id"]})
    assert response.status_code == 200
    assert "Retry experiment" in response.text
    assert f"/api/experiments/{experiment['id']}/resume" in response.text


def test_results_retry_button_absent_when_nothing_to_retry(tmp_path):
    """Route-level proof: a finished experiment shows no retry button."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="completed", trial_statuses=("completed",))
    response = make_client(env).get("/results",
                                    params={"experiment_id": experiment["id"]})
    assert response.status_code == 200
    assert "Retry experiment" not in response.text


def test_watch_statuses_expose_sorted_trial_statuses(tmp_path):
    """The watch poll compares the full status list, not just the completed
    count: a shape where runs fail must expose the failed statuses so the poll
    reloads when they land (user-reported: retried runs failed while the page
    sat on a stale status)."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="running", trial_statuses=("failed", "queued"))
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        view = results_view(conn, experiment, {"halted": False})
    finally:
        conn.close()
    assert view["watch_statuses"] == ["failed", "queued"]  # sorted
    assert view["watch"] is True


def test_results_watch_poll_compares_all_statuses(tmp_path):
    """Route-level proof: the watch script embeds the full sorted status list
    and reloads on ANY change. The old poll reloaded only when the completed
    count changed, so retried runs that failed left the hero stale. Queued
    trials are stable offline: the bare TestClient runs no worker."""
    env, experiment = seed_status_env(
        tmp_path, exp_status="created", trial_statuses=("queued",))
    response = make_client(env).get("/results",
                                    params={"experiment_id": experiment["id"]})
    assert response.status_code == 200
    assert 'const EXPECTED_STATUSES = "queued";' in response.text
    assert "/api/trials?experiment_id=" in response.text
    assert "location.reload()" in response.text


def test_results_hero_has_launch_command_and_export(tmp_path):
    """Phase 4 (plan "copy-command/export"): the hero carries the best trial's
    launch command (server-rendered shell export) + a copy button + export
    download links — shell|json|env only, never csv|md (plan finding :265)."""
    env, experiment_id, trial_ids = seed_results_env(tmp_path)
    response = make_client(env).get("/results")
    assert response.status_code == 200
    # Launch command: the fake build's llama-server path reaches the <pre>.
    assert "llama-server" in response.text
    assert "Copy command" in response.text  # clipboard button
    # Export download links: shell|json|env only.
    assert "/api/export/" in response.text
    for fmt in ("shell", "json", "env"):
        assert f"format={fmt}" in response.text
    assert "format=csv" not in response.text  # csv|md are not implemented
    assert "format=md" not in response.text

# ------------------------------------------- simple mode (plan-simple-mode)


def simple_page(env, **queue_flags) -> str:
    client = TestClient(create_app(env["config"]))
    for name, value in queue_flags.items():
        setattr(client.app.state.queue, name, value)
    response = client.get("/results", params={"experiment_id": env["experiment_id"]})
    assert response.status_code == 200
    return response.text


def block(text: str, element: str) -> str:
    return html.unescape(text.split(f'id="{element}">')[1].split("</pre>")[0])


def table_row(text: str, label: str) -> list[str]:
    row = text.split(f"<th>{label}</th>")[1].split("</tr>")[0]
    return re.findall(r"<td>(.*?)</td>", row)


def test_simple_use_these_settings(tmp_path):
    env = make_env(tmp_path, cmd=None)
    assert searched(env)["kind"] == "use"
    text = simple_page(env)
    assert "<h1>Use these settings</h1>" in text
    assert "32% faster per step than the starting settings" in text
    assert "<th>Starting settings</th><th>Use these</th>" in text
    assert table_row(text, "Time per step") == ["25.0 s", "19.0 s"]
    assert table_row(text, "Answer speed") == ["148.6 tokens/s", "195.6 tokens/s"]
    assert table_row(text, "Prompt speed") == ["284 tokens/s", "373 tokens/s"]
    assert table_row(text, "Free graphics memory (VRAM)") == ["2.0 GB", "2.0 GB"]
    assert table_row(text, "Free memory (RAM)") == ["7.8 GB", "7.8 GB"]
    command = block(text, "command-text")
    assert command.startswith("LD_LIBRARY_PATH=") != hostos.IS_WINDOWS
    assert "--n-cpu-moe 5" in command
    assert "-dev ROCm0" in command and command.endswith("--port 8080")
    assert "Copy command" in text
    # No llama-swap: no entry, and nothing that suggests one.
    assert "Entry for llama-swap" not in text and "llama-swap" not in text.split("<main>")[1]


def test_simple_new_model_with_llamaswap_gets_a_new_entry_block(tmp_path):
    env = make_env(tmp_path)
    searched(env)
    text = simple_page(env)
    assert str(env["swap_file"]) in text and "never changes that file" in text
    entry = yaml.safe_load("models:\n" + block(text, "entry-text"))["models"]
    (only,) = entry.values()
    assert "--port ${PORT}" in only["cmd"] and "--n-cpu-moe 5" in only["cmd"]
    if hostos.IS_WINDOWS:
        assert "env" not in only
    else:
        assert only["env"][0].startswith("LD_LIBRARY_PATH=")


def test_simple_switch_with_the_current_entry_changed(tmp_path):
    env = make_env(tmp_path)
    before = env["swap_file"].read_text()
    assert searched(env, question="current")["kind"] == "switch"
    text = simple_page(env)
    assert "<h1>Switch: 21% faster per step</h1>" in text
    assert "<th>What you run now</th><th>New settings</th>" in text
    assert table_row(text, "Time per step") == ["23.0 s", "19.0 s"]
    assert table_row(text, "Expert layers kept in normal memory") == ["2", "5"]
    assert "Experts are parts of a large model" in text

    entry = yaml.safe_load("models:\n" + block(text, "entry-text"))["models"]["daily"]
    assert entry["ttl"] == 600
    new = entry["cmd"].split()
    old = split_command(expand_cmd(yaml.safe_load(before)["models"]["daily"],
                                   yaml.safe_load(before)))["tokens"]
    # Only the changed settings differ; unknown arguments are all still there.
    assert [(a, b) for a, b in zip(old, hostos.split_command_line(entry["cmd"]), strict=True) if a != b] == [
        ("1024", "512"), ("1024", "512"), ("2", "5")]
    for kept in ("--temp", "--no-mmap", "-ot", "--alias", "--api-key", "not-a-real-key"):
        assert kept in new
    assert "--port 8080" in block(text, "command-text")
    assert env["swap_file"].read_text() == before  # never written


def test_simple_keep_shows_current_and_best_side_by_side(tmp_path):
    env = make_env(tmp_path)

    def machine(settings):
        score = 19.8 if settings["n_batch"] == 512 else 20  # 1%: not enough
        return speed(settings, score=score)

    assert searched(env, machine, question="current")["kind"] == "keep"
    text = simple_page(env)
    assert "<h1>Keep your current settings</h1>" in text
    assert "more than 3% faster" in text and "There is nothing to change" in text
    assert "<th>What you run now</th><th>Best other settings</th>" in text
    assert table_row(text, "Time per step") == ["20.0 s", "19.8 s"]
    assert "-b 1024" in block(text, "command-text")


@pytest.mark.parametrize("question, said", [
    ("current", ["<h1>Only your current settings were measured</h1>", "Measure again with Full"]),
    ("new", ["<h1>Use these settings</h1>", "Full may find faster ones"]),
])
def test_quick_without_mtp_does_not_claim_a_comparison(tmp_path, question, said):
    """Quick only compares MTP settings, so here it measures one set of settings."""
    env = make_env(tmp_path, moe=False, cmd="{server} -m {model} --port ${PORT} -c 16384")
    searched(env, question=question, quick=True)
    text = simple_page(env)
    for expected in ("Quick has no other settings to try for this model", *said):
        assert expected in text
    for claim in ("Nothing we tried", "nothing to change", "already the fastest"):
        assert claim not in text

    searched(env, question=question)  # Full compares batch sizes
    assert "no other settings" not in simple_page(env).lower()


@pytest.mark.parametrize("choice, title, advice", [
    ({"question": "current"}, "Your current settings did not run",
     "Start this model the way you normally do"),
    ({"question": "new"}, "Nothing worked", "Choose a smaller context size"),
])
def test_simple_failures_say_what_to_do(tmp_path, choice, title, advice):
    env = make_env(tmp_path)
    searched(env, lambda s: speed(s, status="failed", reason="oom_load"), **choice)
    conn = database(env)
    try:
        first = list_trials(conn, experiment_id=env["experiment_id"])[0]
        update_trial(conn, first["id"], {"failure_excerpt": "out of memory on ROCm0"})
        for trial in list_trials(conn, experiment_id=env["experiment_id"])[1:]:
            update_trial(conn, trial["id"], {"failure_excerpt": "out of memory on ROCm0"})
    finally:
        conn.close()
    text = simple_page(env)
    assert f"<h1>{title}</h1>" in text and advice in text
    assert "out of memory on ROCm0" in text and "Measure again" in text
    assert 'id="command-text"' not in text


def test_simple_running_shows_step_count_time_and_best_so_far(tmp_path):
    env = make_env(tmp_path)
    create(env, question="current")
    stub = SearchRunner()

    async def main():
        stub.gate, stub.hold_at = asyncio.Event(), 4
        queue = new_queue(env, stub)
        queue.start()
        queue.enqueue_simple(env["experiment_id"])
        await until(lambda: len(stub.calls) == 4)
        text = simple_page(env)
        await queue.stop()
        return text

    text = asyncio.run(main())
    assert "<h1>Measuring</h1>" in text
    assert "Step 2 of 6: Trying how the model guesses ahead" in text
    assert "3 measurements done, at most 29." in text
    assert "At most about 2.2 hours left" in text
    assert "Fastest so far" in text and table_row(text, "Time per step")[0].endswith(" s")
    assert "setInterval(watch, 5000)" in text and "/api/experiments/" in text
    assert "Try again" not in text


def test_simple_waiting_paused_error_and_stopped(tmp_path):
    env = make_env(tmp_path)
    create(env, question="current")
    assert "Start measuring" in simple_page(env)  # created, never started

    def set_experiment(**fields):
        conn = database(env)
        try:
            update_experiment(conn, env["experiment_id"], fields)
        finally:
            conn.close()

    set_experiment(status="running")
    waiting = simple_page(env, halted=True)
    assert "waiting for the graphics card" in waiting and "Try again" in waiting
    assert "setInterval" not in waiting and "<h1>Measuring</h1>" not in waiting

    set_experiment(status="paused")
    assert "paused. Nothing is running" in simple_page(env)
    set_experiment(error="experiment 2: search failed (ValueError: example)")
    failed = simple_page(env)
    assert "stopped by an error" in failed and "ValueError: example" in failed
    assert "Try again" in failed

    set_experiment(status="cancelled", error=None)
    stopped = simple_page(env)
    assert "was stopped" in stopped and "Try again" not in stopped
    assert 'href="/start?question=current"' in stopped


def test_simple_says_when_the_entry_changed_or_left(tmp_path):
    env = make_env(tmp_path)
    searched(env, question="current")
    original = env["swap_file"].read_text()
    env["swap_file"].write_text(original.replace("-c 16384", "-c 16384 --verbose"))
    changed = simple_page(env)
    assert "was changed after it was measured" in changed
    assert "--verbose" in block(changed, "entry-text")
    env["swap_file"].write_text("models:\n  other:\n    cmd: llama-server\n")
    gone = simple_page(env)
    assert "can no longer be read" in gone and "--temp 0.7" in block(gone, "command-text")
    env["swap_file"].write_text("models:\n  daily:\n    cmd: llama-server \"unbalanced\n")
    assert "can no longer be read" in simple_page(env)


@pytest.mark.parametrize("kind", ["grid", "bayesian"])
def test_experiments_of_other_strategies_still_open(tmp_path, kind):
    env, experiment_id, _trials = seed_results_env(tmp_path)
    env["experiment_id"] = experiment_id
    conn = database(env)
    try:
        update_experiment(conn, env["experiment_id"], {"strategy": {"type": kind}})
    finally:
        conn.close()
    text = simple_page(env)
    assert "Best settings" in text and "All runs" in text and "answer speed" in text
