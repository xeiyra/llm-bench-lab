"""Simple mode's home and start pages (plan-simple-mode phase 6), and
what happens to a current llama-swap entry on its way into a measurement.

Offline through TestClient; the llama-swap config and the models are invented
(tests/simple_support.py).
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lbl import llamacpp
from lbl.config import Config
from lbl.core import hostos
from lbl.db.repo import get_build, get_experiment, get_model, list_trials
from lbl.main import create_app
from lbl.runner import lifecycle, local
from lbl.runner.queue import QueueService
from lbl.services import simple
from lbl.services.events import EventBus
from lbl.ui.beginner import machine_line
from m2_support import make_runner
from simple_support import (
    ENTRY,
    create,
    database,
    make_env,
    prepare,
    searched,
)
from test_simple_queue import VRAM_MB, speed, status, until


def page(env, path: str, **params) -> str:
    response = TestClient(create_app(env["config"])).get(path, params=params)
    assert response.status_code == 200
    return response.text


# ------------------------------------------------------------------- home


def test_home_offers_both_questions_with_a_llamaswap_config(tmp_path):
    text = page(make_env(tmp_path), "/")
    assert "Find settings for a model" in text and "Improve what I run now" in text
    assert 'href="/results"' in text and "RAM" in text


def test_home_without_llamaswap_offers_only_new_settings(tmp_path):
    text = page(make_env(tmp_path, cmd=None), "/")
    assert "Find settings for a model" in text
    assert "Improve what I run now" not in text


def test_home_with_an_unreadable_llamaswap_config(tmp_path):
    env = make_env(tmp_path)
    env["swap_file"].write_text("models: [not, a, mapping\n")
    assert "Improve what I run now" not in page(env, "/")
    start = page(env, "/start", question="current")
    assert "No llama-swap config can be read" in start and "Start measuring" not in start


def test_start_without_models(tmp_path):
    client = TestClient(create_app(Config(data_dir=tmp_path)))
    assert "No models yet" in client.get("/start").text


def test_a_long_graphics_card_name_is_shortened():
    line = machine_line({"gpu_name": "Vendor, Inc. [V] Chip 1 [Example X 100]"})
    assert line.startswith("Your graphics card: Example X 100, ")


def test_a_relative_program_counts_from_the_config_folder(tmp_path):
    env = make_env(tmp_path)
    program = os.path.relpath(env["server"], env["swap_file"].parent)
    env["swap_file"].write_text(env["swap_file"].read_text().replace(str(env["server"]),
                                                                     f"./{program}"))
    assert "another llama-server" not in page(env, "/start", question="current")


def test_advanced_view_leads_back_to_the_simple_one(tmp_path):
    env = make_env(tmp_path)
    assert 'href="/ui"' in page(env, "/")
    for path in ("/ui", "/ui/builder", "/ui/models", "/ui/builds", "/ui/compare", "/ui/settings"):
        assert '<a href="/">← Simple view</a>' in page(env, path), path


# ------------------------------------------------------------- start: new


def test_start_new_shows_model_context_options_and_time(tmp_path):
    env = make_env(tmp_path, cmd=None)
    text = page(env, "/start", model_id=env["model_id"])
    assert "model — 0.0 GB" in text
    assert 'value="40960"' in text and "a token is about three quarters of a word" in text
    assert "This takes up to about 4.2 hours" in text
    assert "Start measuring" in text and "/api/experiments/simple" in text
    assert '<details >' in text  # options closed by default
    assert '<option value="q8_0" selected>' in text and "Graphics memory: " in text
    assert "No llama-swap" not in text

    chosen = page(env, "/start", model_id=env["model_id"], n_ctx="16384", quick=1,
                  cache_quality="q4_0")
    assert 'value="16384"' in chosen and '<details open>' in chosen
    assert '<option value="q4_0" selected>' in chosen
    assert '"quick": true' in chosen and '"cache_quality": "q4_0"' in chosen


@pytest.mark.parametrize("choice, text", [
    ({"n_ctx": 4096}, "at least 9000 tokens"),
    ({"model_id": 999}, "no longer in the list"),
])
def test_start_new_blockers(tmp_path, choice, text):
    env = make_env(tmp_path, cmd=None)
    setup = prepare(env, **choice)
    assert text in setup.blockers[0]
    conn = database(env)
    try:
        with pytest.raises(ValueError, match=text):
            simple.create(conn, env["config"], setup)
    finally:
        conn.close()


def test_start_new_leaves_out_models_whose_file_is_gone(tmp_path):
    env = make_env(tmp_path, cmd=None)
    env["model_file"].rename(env["model_file"].with_suffix(".moved"))
    assert "No models yet" in page(env, "/start")
    assert prepare(env).blockers


def test_start_new_says_when_the_model_cannot_fit(tmp_path):
    env = make_env(tmp_path, cmd=None)
    env["config"].vram_reserve_mb = VRAM_MB - 200
    assert "does not fit in the memory" in prepare(env).blockers[0]


def test_start_new_says_when_the_minimum_cannot_be_reached(tmp_path):
    env = make_env(tmp_path, cmd=None)
    assert prepare(env).blockers == []
    assert "use at least 13.9 GB" in prepare(env, vram_min_mb=14270).blockers[0]


def test_new_settings_start_with_the_chosen_memory_and_context(tmp_path):
    env = make_env(tmp_path, cmd=None)
    create(env, n_ctx=12000, vram_limit_mb=14000, vram_min_mb=600, cache_quality="f16")
    conn = database(env)
    try:
        strategy = get_experiment(conn, env["experiment_id"])["strategy"]
    finally:
        conn.close()
    assert strategy["start"]["n_ctx"] == 12000 and strategy["start"]["type_k"] == "f16"
    assert strategy["budgets"]["vram_budget_mb"] == 14000
    assert strategy["budgets"]["vram_floor_mb"] == 600


def slider(text: str, name: str = "vram_limit_mb") -> dict[str, int]:
    tag = re.search(rf'<input type="range" name="{name}"[^>]*>', text).group(0)
    return {k: int(v) for k, v in re.findall(r'(min|max|step|value)="(\d+)"', tag)}


@pytest.mark.parametrize("question", ["new", "current"])
def test_start_has_a_graphics_memory_slider(tmp_path, question):
    env = make_env(tmp_path)
    text = page(env, "/start", question=question)
    shown = slider(text)
    assert shown["value"] == shown["max"] == VRAM_MB - 512
    assert (shown["max"] - shown["min"]) % shown["step"] == 0  # the top can be reached
    assert '"vram_limit_mb": null' in text

    text = page(env, "/start", question=question, vram_limit_mb="8176")
    assert slider(text)["value"] == 8176 and '"vram_limit_mb": 8176' in text
    assert "8.0 GB of 16.0 GB, leaves 8.0 GB for other programs" in text

    for no_limit in (VRAM_MB - 512, VRAM_MB * 2, 0, "", "abc"):
        text = page(env, "/start", question=question, vram_limit_mb=no_limit)
        assert '"vram_limit_mb": null' in text


def test_start_has_a_slider_for_the_least_graphics_memory(tmp_path):
    env = make_env(tmp_path)
    text = page(env, "/start")
    least, most = slider(text, "vram_min_mb"), slider(text)
    assert least["value"] == least["min"] < least["step"] and least["max"] == most["max"]
    assert (most["min"] - least["min"]) % least["step"] == 0  # both stop at the same values
    assert "No minimum" in text and "up to 15.5 GB" in text
    # What the page sends when nobody touched it.
    assert '"vram_min_mb": null' in page(env, "/start", vram_min_mb=least["min"])

    text = page(env, "/start", vram_limit_mb=8176, vram_min_mb=1008)
    assert '"vram_min_mb": 1008' in text and "1.0 GB to 8.0 GB" in text
    # Never above the other one; without meaning for an existing entry.
    both = page(env, "/start", vram_limit_mb=8176, vram_min_mb=12272)
    assert slider(both, "vram_min_mb")["value"] == slider(both)["value"] == 8176
    assert '"vram_min_mb": null' in page(env, "/start", question="current", vram_min_mb=1008)


@pytest.mark.parametrize("limit", [None, 100])
def test_a_choice_can_be_checked_without_a_reload(tmp_path, limit):
    """They swap ``#check`` for the new page's. So it holds all that depends on
    the choice, and no slider and no code: a swapped-in script never runs."""
    text = page(make_env(tmp_path), "/start", **({"vram_limit_mb": limit} if limit else {}))
    check = text.split('<div id="check">')[1].split("</div>")[0]
    assert ('class="blocker"' in check) == (limit is not None)
    assert ('id="choice-body"' in check and 'id="start-button"' in check) == (limit is None)
    assert "range" not in check and "function" not in check
    assert "function startMeasuring" in text
    assert "onchange=\"this.form.submit()" not in text


@pytest.mark.parametrize("question, advice", [
    ("new", "Raise the limit under “Graphics memory”"),
    ("current", "more than your limit of 0.1 GB"),
])
def test_start_says_when_the_limit_is_too_low(tmp_path, question, advice):
    assert advice in prepare(make_env(tmp_path), question=question,
                             vram_limit_mb=100).blockers[0]


def test_start_button_keeps_the_limit_and_the_result_shows_it(tmp_path):
    env = make_env(tmp_path)
    client = TestClient(create_app(env["config"]))
    assert client.post("/api/experiments/simple", json={"vram_limit_mb": 0}).status_code == 422
    made = client.post("/api/experiments/simple",
                       json={"question": "current", "quick": True, "vram_limit_mb": 8192})
    conn = database(env)
    try:
        strategy = get_experiment(conn, made.json()["experiment_id"])["strategy"]
    finally:
        conn.close()
    assert strategy["vram_limit_mb"] == strategy["budgets"]["vram_budget_mb"] == 8192

    searched(env, lambda s: speed(s, baseline=1000, vram=VRAM_MB - 1000 - 6144),
             vram_limit_mb=8192)
    text = page(env, "/results", experiment_id=env["experiment_id"])
    assert "up to 8.0 GB of graphics memory" in text
    assert "Graphics memory the model used" in text and "6.0 GB" in text


# --------------------------------------------------------- start: current


def test_start_current_shows_the_entry_with_its_own_context(tmp_path):
    env = make_env(tmp_path, entry_extra={"env": ["SOMETHING=1"]})
    text = page(env, "/start", question="current")
    assert f'<option value="{ENTRY}" selected>' in text
    assert 'value="16384"' in text
    assert "environment variables" in text and "not used while measuring" in text
    assert "names no graphics card. It is measured on ROCm0" in text
    assert "Options" not in text and 'name="vram_min_mb"' not in text
    assert "Start measuring" in text


@pytest.mark.parametrize("cmd, text", [
    ("docker run image -m {model}", "does not start llama-server directly"),
    ("{server} -hf someone/model --port ${PORT}", "names no model file"),
    ("{server} -m /path/to/models/other.gguf -c 16384", "not among your scanned models"),
    ("{server} -m {model} -c 16384 --temp ${env.TEMP}", "fills in when it runs"),
    ("{server} -m {model} -c 16384 -np 4", "each gets 4096"),
    ("{server} -m {model} -c 16384 -md /path/to/draft.gguf", "was not found"),
    ("{server} -m {model} -c 16384 --device ROCm0,ROCm1", "cannot measure"),
    ("{server} -m {model} -c 16384 --device none", "runs without the graphics card"),
    ("{server} -m {model} -c 16384 -b", "missing its value"),
    ('{server} -m {model} -c 16384 "unbalanced', "cannot be read"),
])
def test_start_current_says_why_an_entry_cannot_be_measured(tmp_path, cmd, text):
    env = make_env(tmp_path, cmd=cmd)
    blockers = prepare(env, question="current").blockers
    assert text in blockers[0]
    shown = page(env, "/start", question="current")
    assert 'class="blocker"' in shown and "Start measuring" not in shown


def test_start_current_names_a_missing_entry(tmp_path):
    assert "There is no entry" in prepare(make_env(tmp_path), question="current",
                                          entry="gone").blockers[0]


@pytest.mark.parametrize("name, text", [
    ("llama-swap", "llama-swap is running"),
    ("llama-server", "Another program (llama-server)"),
])
def test_start_says_who_holds_the_gpu(tmp_path, name, text):
    env = make_env(tmp_path)
    assert text not in page(env, "/start")
    process = tmp_path / "proc" / "4242"
    process.mkdir()
    (process / "cmdline").write_bytes(f"/usr/bin/{name}\0--port\0x\0".encode())
    for question in ("new", "current"):
        assert text in page(env, "/start", question=question)


def test_start_button_creates_and_starts(tmp_path):
    env = make_env(tmp_path)
    client = TestClient(create_app(env["config"]))
    bad = client.post("/api/experiments/simple", json={"question": "current", "n_ctx": 100})
    assert bad.status_code == 400 and "at least 9000" in bad.json()["detail"]
    made = client.post("/api/experiments/simple", json={"question": "current", "quick": True})
    env["experiment_id"] = made.json()["experiment_id"]
    assert status(env) == "running"
    conn = database(env)
    try:
        experiment = get_experiment(conn, env["experiment_id"])
    finally:
        conn.close()
    assert experiment["name"] == f"Improve: {ENTRY}"
    assert experiment["strategy"]["quick"] and experiment["strategy"]["start"]["n_ctx"] == 16384
    # The key is not stored: not needed, and the lab must reach its own server.
    assert "not-a-real-key" not in str(experiment)


# --------------------------------------------------- what really runs


def test_unknown_arguments_reach_the_measured_command(tmp_path, monkeypatch):
    """Through the real runner and the fake llama-server: the server command
    carries the entry's own options, and the stored trials replay to a result."""
    monkeypatch.setattr(lifecycle, "HEALTH_POLL_INTERVAL_S", 0.05)
    monkeypatch.setattr(lifecycle, "BASELINE_SETTLE_S", 0.0)
    monkeypatch.setattr(local, "SAMPLE_FLUSH_INTERVAL_S", 0.01)
    env = make_env(tmp_path, moe=False, cmd=(
        "{server} -m {model} --port ${PORT} -c 16384 --temp 0.7 --no-mmap "
        "-ot \"a b=CPU\" --api-key not-a-real-key --host 0.0.0.0 --metrics"))
    env["server_script"].write_text('{"timings": {"prompt_n": 100, "prompt_ms": 100.0, '
                                    '"predicted_n": 100, "predicted_ms": 1000.0}}')
    create(env, question="current", quick=True)
    runner = make_runner(env["config"], gpu_script={"vram_used_mb": 8000})

    async def main():
        queue = QueueService(env["config"], Path(env["config"].data_dir) / "lbl.db",
                             runner, events=EventBus())
        queue.start()
        queue.enqueue_simple(env["experiment_id"])
        await until(lambda: status(env) in ("completed", "paused"), timeout=60)
        await queue.stop()

    asyncio.run(main())
    conn = database(env)
    try:
        experiment = get_experiment(conn, env["experiment_id"])
        trials = list_trials(conn, experiment_id=env["experiment_id"])
    finally:
        conn.close()
    assert experiment["strategy"]["verdict"]["kind"] == "keep", trials[0]["failure_excerpt"]
    command = next(line for line in trials[0]["command_lines"]
                   if "llama-server" in line)
    assert f"--temp 0.7 --no-mmap -ot {hostos.quote_arg('a b=CPU')}" in command
    assert command.count("--metrics") == 1 and command.count("--host") == 1
    assert "not-a-real-key" not in command and "0.0.0.0" not in command


@pytest.mark.parametrize("moe, extra", [
    # A separate draft file for a model without MTP layers, two ways.
    (False, "-md {draft} --spec-type draft-dflash --spec-draft-n-max 8"),
    (False, "--model-draft {draft} --spec-type draft-mtp"),
    (False, "-md {draft} --spec-draft-n-max 8"),
    # Automatic fitting, which the advanced view's rules do not mix with these.
    (True, "--fit on -ngl 99 --n-cpu-moe 2"),
    (False, "-fit on -fa -ctk q8_0"),
])
def test_an_entry_that_runs_today_is_measured(tmp_path, moe, extra):
    env = make_env(tmp_path, moe=moe,
                   cmd="{server} -m {model} --port ${PORT} -c 16384 " + extra)
    verdict = searched(env, question="current")
    assert verdict["kind"] in ("keep", "switch")
    conn = database(env)
    try:
        experiment = get_experiment(conn, env["experiment_id"])
        trials = list_trials(conn, experiment_id=env["experiment_id"])
        build = get_build(conn, experiment["build_id"])
        model = get_model(conn, env["model_id"])
    finally:
        conn.close()
    assert not [t for t in trials if t["status"] != "completed"]
    assert len({t["config"].get("n_batch") for t in trials}) > 1  # others ran too
    argv, _ = llamacpp.build_server_command(trials[0]["config"], build,
                                            model_path=model["shard_paths"][0])
    command = " ".join(argv)
    if "draft" in extra:
        assert f"--spec-draft-model {tmp_path / 'helpers' / 'helper.gguf'}" in command
    else:
        assert "-fit on" in command


def test_cpu_offload_alone_is_still_refused_with_fit_for_new_experiments(tmp_path):
    """The exception is for what runs today, not a change to the rules."""
    from lbl.validity import validate_config
    from m2_support import DEVICE_TABLE, full_capabilities
    rules = validate_config({"fit": "on", "n_ctx": 16384}, modules=["agent_replay"],
                            capabilities=full_capabilities(), device="ROCm0",
                            device_by_name={d["device"]: d for d in DEVICE_TABLE})
    assert [r["rule"] for r in rules] == ["fit_exclusion"]


def test_an_entry_on_the_integrated_gpu(tmp_path):
    env = make_env(tmp_path, cmd="{server} -m {model} -c 16384 --device Vulkan1")
    setup = prepare(env, question="current")
    assert setup.blockers == [] and setup.device == "Vulkan1"
    create(env, question="current")
    conn = database(env)
    try:
        assert get_experiment(conn, env["experiment_id"])["allow_igpu"]
    finally:
        conn.close()


def test_mtp_off_leaves_the_entry_without_draft_settings(tmp_path):
    env = make_env(tmp_path)

    def machine(settings):
        return speed(settings, score=10 if "spec_type" not in settings else 30)

    verdict = searched(env, machine, question="current", quick=True)
    assert verdict["kind"] == "switch" and "spec_type" not in verdict["settings"]
    text = page(env, "/results", experiment_id=env["experiment_id"])
    entry = text.split('id="entry-text">')[1].split("</pre>")[0]
    for gone in ("--spec-type", "--spec-draft-n-max", "--draft-p-min"):
        assert gone not in entry
    assert "--no-mmap" in entry and "--alias my-model" in entry and "ttl: 600" in entry
