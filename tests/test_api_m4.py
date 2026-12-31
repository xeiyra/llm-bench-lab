"""M4 API tests (plan-m4 A2-A8 surface): experiment fields round-trip, grid
start expansion with registry filtering, queue-time rejection with rule-id
excerpts and ZERO subprocesses, over-budget rejection BEFORE launch with the
placement persisted, estimate endpoints, presets -> experiments, export
endpoint formats, and the M4 UI pages rendering with vendored Plotly."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from fakes import MEMINFO_FIXTURE
from lbl.core import hostos
from lbl.db import connect
from lbl.db.repo import (
    create_experiment,
    get_trial,
    insert_measurement,
    insert_trial,
    list_trials,
    update_experiment,
    upsert_model,
)
from lbl.main import create_app
from lbl.services.models import scan_model_dir
from m2_support import seed_env


def make_client(env):
    return TestClient(create_app(env["config"]))


def no_invocations(env):
    """Zero subprocesses: the fake binaries were never invoked."""
    log = env["invocation_log"]
    return not Path(log).exists() or not Path(log).read_text().strip()


def hermetic_meminfo(env):
    """Fake meminfo so budget arithmetic never reads the real /proc."""
    proc = Path(env["config"].proc_root)
    proc.mkdir(parents=True, exist_ok=True)
    (proc / "meminfo").write_text(MEMINFO_FIXTURE)


def scanned_model(env):
    """Re-scan the synthetic model dir so the row carries shard_paths
    (seed_model stores only the path): the placement estimator needs headers."""
    row = scan_model_dir(env["config"].data_dir.parent / "model")
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        return upsert_model(conn, row)
    finally:
        conn.close()


# ------------------------------------------------------- experiment fields

def test_experiment_m4_fields_round_trip(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    space = {"n_cpu_moe": {"type": "choice", "values": [0, 8]}}
    strategy = {"type": "grid", "validity": {"rule_set": "m5-v1",
                                             "rules": {"n_ctx_covers_prompts": {"n_gen": 64}}}}
    response = client.post("/api/experiments", json={
        "name": "m4-exp", "description": "d", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"], "space": space,
        "strategy": strategy,
        "objectives": [{"metric": "tg_tps", "direction": "maximize"}],
        "constraints": [{"metric": "vram_peak_mb", "comparator": "<=",
                         "source": "vram_budget_mb"}],
        "modules": ["throughput"], "repetitions": 2, "allow_igpu": True,
    })
    assert response.status_code == 200
    experiment = response.json()["experiment"]
    assert experiment["space"] == space
    assert experiment["strategy"] == strategy
    assert experiment["objectives"][0]["metric"] == "tg_tps"
    assert experiment["constraints"][0]["source"] == "vram_budget_mb"
    assert experiment["modules"] == ["throughput"]
    assert experiment["repetitions"] == 2
    assert experiment["allow_igpu"] is True

    patched = client.patch(f"/api/experiments/{experiment['id']}",
                           json={"allow_igpu": False, "repetitions": 1}).json()
    assert patched["experiment"]["allow_igpu"] is False
    assert patched["experiment"]["repetitions"] == 1


def test_bayesian_create_and_start_two_objectives(tmp_path):
    """The builder's bayesian path at the API level: a multi-objective experiment
    (token generation + prompt read) is stored with its strategy/count/objectives,
    and starting it hands off to the queue's ask-tell mode — no upfront trials,
    the study drives them one at a time."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    experiment_id = client.post("/api/experiments", json={
        "name": "bayes-tg-pp", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": {"n_cpu_moe": {"type": "choice", "values": [0, 14, 28]},
                  "n_ctx": {"type": "fixed", "value": 32768}},
        "strategy": {"type": "bayesian", "count": 6},
        "objectives": [{"metric": "tg_tps", "direction": "maximize"},
                       {"metric": "pp_tps", "direction": "maximize"}],
        "modules": ["throughput"],
    }).json()["experiment"]["id"]

    started = client.post(f"/api/experiments/{experiment_id}/start")
    assert started.status_code == 200
    body = started.json()
    assert body["mode"] == "bayesian"
    assert body["budget"] == 6
    assert body["status"] == "running"
    assert body["experiment"]["strategy"]["type"] == "bayesian"


# ------------------------------------------------- grid start + filtering (A2)

def test_start_expands_grid_and_filters_invalid_combos(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    # n_ubatch 2048 > n_batch 1024 fails; 512 passes. One queued, one rejected.
    space = {
        "n_ubatch": {"type": "choice", "values": [2048, 512]},
        "n_batch": {"type": "fixed", "value": 1024},
    }
    experiment_id = client.post("/api/experiments", json={
        "name": "grid", "model_ids": [env["model_id"]], "build_id": env["build_id"],
        "devices": ["ROCm0"], "space": space, "strategy": {"type": "grid"},
    }).json()["experiment"]["id"]

    body = client.post(f"/api/experiments/{experiment_id}/start").json()
    assert len(body["queued"]) == 1
    assert body["rejected"] and len(body["rejected"]) == 1
    rejection = body["rejected"][0]
    assert rejection["failure_reason"] == "unsupported_config"
    assert "n_ubatch_le_n_batch" in rejection["excerpt"]  # rule id named
    assert no_invocations(env)  # zero subprocesses

    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        rejected_row = get_trial(conn, rejection["trial_id"])
        assert rejected_row["status"] == "failed"
        assert rejected_row["config"]["n_ubatch"] == 2048
    finally:
        conn.close()


def test_start_random_strategy_seeded(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    space = {"n_cpu_moe": {"type": "choice", "values": [0, 8, 14, 21]}}
    experiment_id = client.post("/api/experiments", json={
        "name": "rand", "model_ids": [env["model_id"]], "build_id": env["build_id"],
        "devices": ["ROCm0"], "space": space,
        "strategy": {"type": "random", "count": 3, "seed": 11},
    }).json()["experiment"]["id"]
    body = client.post(f"/api/experiments/{experiment_id}/start").json()
    assert len(body["queued"]) == 3
    # Over-cap space -> 400 at start time (expansion raises ValueError).
    big = client.post("/api/experiments", json={
        "name": "big", "model_ids": [env["model_id"]], "build_id": env["build_id"],
        "devices": ["ROCm0"],
        "space": {"a": {"type": "int_range", "lo": 0, "hi": 100},
                  "b": {"type": "int_range", "lo": 0, "hi": 100}},
    }).json()["experiment"]["id"]
    response = client.post(f"/api/experiments/{big}/start")
    assert response.status_code == 400
    assert "cap" in response.json()["detail"]


def test_queue_time_m2_excerpts_stay_pinned(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    experiment_id = client.post("/api/experiments", json={
        "name": "m2-excerpts", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
    }).json()["experiment"]["id"]
    body = client.post(f"/api/experiments/{experiment_id}/start", json={
        "configs": [{"device": "ROCm9"},
                    {"device": "Vulkan1"},
                    {"extra_shards": [str(tmp_path / "gone.gguf")]}],
    }).json()
    excerpts = {r["excerpt"] for r in body["rejected"]}
    assert body["queued"] == []
    assert "device 'ROCm9' not in the build's device table" in excerpts
    assert "device 'Vulkan1' is an iGPU (excluded from trials)" in excerpts
    assert any(e.startswith("unreadable extra_shards:") for e in excerpts)
    assert no_invocations(env)


def test_allow_igpu_experiment_accepts_igpu(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    experiment_id = client.post("/api/experiments", json={
        "name": "igpu-ok", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["Vulkan1"], "allow_igpu": True,
    }).json()["experiment"]["id"]
    body = client.post(f"/api/experiments/{experiment_id}/start",
                       json={"configs": [{"device": "Vulkan1"}]}).json()
    assert len(body["queued"]) == 1


# ------------------------------------------- over-budget rejection (A4, pre-launch)

def test_over_budget_config_rejected_before_launch_with_placement(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    hermetic_meminfo(env)
    model_id = scanned_model(env)
    # Tiny VRAM budget: 600 MiB card - 512 MiB reserve = 88 MiB; the estimate
    # (compute buffers alone are 512 MiB + KV) is far over -> rejected.
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        conn.execute(
            "UPDATE builds SET devices = ? WHERE id = ?",
            (json.dumps([{"device": "ROCm0", "description": "tiny",
                          "vram_mb": 600, "free_mb": 600, "is_igpu": False}]),
             env["build_id"]))
        conn.commit()
        experiment_id = clientless_experiment(conn, env, model_id)
    finally:
        conn.close()

    client = make_client(env)
    body = client.post(f"/api/experiments/{experiment_id}/start", json={
        "configs": [{"n_ctx": 204800, "type_k": "q8_0", "type_v": "q8_0"}],
    }).json()
    assert body["queued"] == []
    rejection = body["rejected"][0]
    assert rejection["failure_reason"] == "unsupported_config"
    assert "placement_budget" in rejection["excerpt"]
    assert no_invocations(env)  # rejected BEFORE launch

    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        rejected_row = get_trial(conn, rejection["trial_id"])
        # Placement persisted on the REJECTED row too (migration 004).
        assert rejected_row["placement"] is not None
        assert rejected_row["placement"]["vram_peak_mb"] > 0
    finally:
        conn.close()


def test_below_floor_config_rejected_before_launch(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    hermetic_meminfo(env)
    model_id = scanned_model(env)
    client = make_client(env)
    # Floor above any possible estimate: the config is rejected at queue time.
    experiment_id = client.post("/api/experiments", json={
        "name": "vram-floor", "model_ids": [model_id],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "strategy": {"type": "grid", "validity": {
            "rule_set": "m5-v1",
            "rules": {"placement_floor": {"min_vram_mb": 100000}}}},
    }).json()["experiment"]["id"]
    body = client.post(f"/api/experiments/{experiment_id}/start",
                       json={"configs": [{}]}).json()
    assert body["queued"] == []
    rejection = body["rejected"][0]
    assert rejection["failure_reason"] == "unsupported_config"
    assert "placement_floor" in rejection["excerpt"]
    assert no_invocations(env)  # rejected BEFORE launch


def clientless_experiment(conn, env, model_id) -> int:
    return create_experiment(conn, {
        "name": "over-budget", "description": "", "model_ids": [model_id],
        "build_id": env["build_id"], "devices": ["ROCm0"],
    })


def test_queued_trial_carries_placement(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    hermetic_meminfo(env)
    model_id = scanned_model(env)
    client = make_client(env)
    experiment_id = client.post("/api/experiments", json={
        "name": "placement-persist", "model_ids": [model_id],
        "build_id": env["build_id"], "devices": ["ROCm0"],
    }).json()["experiment"]["id"]
    body = client.post(f"/api/experiments/{experiment_id}/start", json={
        "configs": [{"n_ctx": 1024}],
    }).json()
    assert len(body["queued"]) == 1
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        trial = get_trial(conn, body["queued"][0])
        assert trial["placement"] is not None
        assert trial["placement"]["vram_peak_mb"] > 0
        assert "components" in trial["placement"]
    finally:
        conn.close()


# ------------------------------------------------------------- estimate (A2)

def test_estimate_endpoints(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    space = {"n_cpu_moe": {"type": "choice", "values": [0, 8]},
             "moe_cache_mib": {"type": "int_range", "lo": 0, "hi": 1024, "step": 1024}}

    # Pre-create review: nothing persisted.
    before = client.get("/api/experiments").json()["experiments"]
    review = client.post("/api/experiments/estimate", json={
        "model_ids": [env["model_id"]], "build_id": env["build_id"],
        "devices": ["ROCm0"], "space": space, "strategy": {"type": "grid"},
        "modules": ["throughput"], "repetitions": 1,
    }).json()
    assert review["expanded"] == 4
    assert review["valid"] == 4
    assert review["invalid"] == 0
    assert review["time_estimate_s"] > 0
    assert len(review["rows"]) == 4
    row = review["rows"][0]
    assert set(row) == {"config", "device", "valid", "violations",
                        "placement", "budgets"}
    assert row["valid"] is True
    after = client.get("/api/experiments").json()["experiments"]
    assert len(after) == len(before)  # review persists nothing

    # Existing experiment: same payload from its stored definition.
    experiment_id = client.post("/api/experiments", json={
        "name": "est", "model_ids": [env["model_id"]], "build_id": env["build_id"],
        "devices": ["ROCm0"], "space": space, "strategy": {"type": "grid"},
    }).json()["experiment"]["id"]
    again = client.get(f"/api/experiments/{experiment_id}/estimate").json()
    assert again["expanded"] == 4
    assert again["valid"] == 4

    # Invalid combos show up as filtered rows with violations.
    bad = client.post("/api/experiments/estimate", json={
        "model_ids": [env["model_id"]], "build_id": env["build_id"],
        "devices": ["ROCm0"],
        "space": {"n_ubatch": {"type": "choice", "values": [2048, 512]},
                  "n_batch": {"type": "fixed", "value": 1024}},
    }).json()
    assert bad["valid"] == 1 and bad["invalid"] == 1


def test_estimate_bayesian_returns_budget_preview(tmp_path):
    """The review/estimate endpoints handle a bayesian strategy WITHOUT
    raising: the budget preview (trial count + time estimate) replaces the
    config list — build_configs is never called for it (strategy.py raises).
    Same payload from a stored experiment's definition; nothing persisted."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    space = {"n_cpu_moe": {"type": "int_range", "lo": 0, "hi": 48, "step": 1}}
    strategy = {"type": "bayesian", "count": 6}

    before = client.get("/api/experiments").json()["experiments"]
    review = client.post("/api/experiments/estimate", json={
        "model_ids": [env["model_id"]], "build_id": env["build_id"],
        "devices": ["ROCm0"], "space": space, "strategy": strategy,
        "modules": ["throughput"], "repetitions": 1,
    })
    assert review.status_code == 200
    data = review.json()
    assert data["expanded"] == 6          # budget = trial count
    assert data["valid"] is None          # no upfront validity gate
    assert data["invalid"] is None
    assert data["rows"] == []             # no config list
    assert data["note"]                   # ask-tell explanation
    assert data["time_estimate_s"] > 0    # count x heuristic trial seconds
    assert len(client.get("/api/experiments").json()["experiments"]) == len(before)

    # Stored bayesian experiment: same budget preview from its definition.
    experiment_id = client.post("/api/experiments", json={
        "name": "bayes-est", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": space, "strategy": strategy,
        "objectives": [{"metric": "tg_tps", "direction": "maximize"}],
    }).json()["experiment"]["id"]
    again = client.get(f"/api/experiments/{experiment_id}/estimate")
    assert again.status_code == 200
    assert again.json()["expanded"] == 6
    assert again.json()["valid"] is None


# ---------------------------------------------------------- presets (A7)

def test_presets_endpoint_and_create_valid_experiments(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    presets = client.get("/api/presets").json()["presets"]
    by_name = {p["name"]: p for p in presets}
    assert set(by_name) == {"baseline", "placement-sweep"}

    # Baseline preset -> one trial.
    baseline = by_name["baseline"]
    exp_id = client.post("/api/experiments", json={
        "name": "from-baseline", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": baseline["space"], "strategy": baseline["strategy"],
        "modules": baseline["modules"],
    }).json()["experiment"]["id"]
    body = client.post(f"/api/experiments/{exp_id}/start").json()
    assert len(body["queued"]) == 1
    assert body["rejected"] == []

    # Placement sweep -> 30 trials (6 x 5), none rejected at these budgets.
    sweep = by_name["placement-sweep"]
    exp_id = client.post("/api/experiments", json={
        "name": "from-sweep", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": sweep["space"], "strategy": sweep["strategy"],
        "modules": sweep["modules"],
    }).json()["experiment"]["id"]
    body = client.post(f"/api/experiments/{exp_id}/start").json()
    assert len(body["queued"]) == 30
    assert body["rejected"] == []
    assert no_invocations(env)


# ------------------------------------------------------------- export (A6)

def test_export_endpoint_formats(tmp_path, monkeypatch):
    env = seed_env(tmp_path)
    client = make_client(env)
    trial_id = env["trial_id"]
    monkeypatch.setattr(hostos, "IS_WINDOWS", False)  # the export as on Linux

    shell = client.get(f"/api/trials/{trial_id}/export", params={"format": "shell"})
    assert shell.status_code == 200
    assert shell.headers["content-type"].startswith("text/plain")
    assert f"trial-{trial_id}.sh" in shell.headers["content-disposition"]
    content = shell.text
    assert f"# trial: {trial_id}" in content
    assert "451ada150" in content  # build commit
    assert "export LD_LIBRARY_PATH=" in content

    as_json = client.get(f"/api/trials/{trial_id}/export", params={"format": "json"})
    assert as_json.headers["content-type"].startswith("application/json")
    assert f"trial-{trial_id}.json" in as_json.headers["content-disposition"]
    document = json.loads(as_json.text)
    assert document["trial_id"] == trial_id
    assert document["build_commit"] == "451ada150"
    assert document["config"] == get_trial_config(env, trial_id)

    env_block = client.get(f"/api/trials/{trial_id}/export", params={"format": "env"})
    assert f"trial-{trial_id}.env" in env_block.headers["content-disposition"]
    kv = [line for line in env_block.text.splitlines()
          if "=" in line and not line.startswith("#")]
    assert kv[0].startswith("LD_LIBRARY_PATH=")

    assert client.get(f"/api/trials/{trial_id}/export",
                      params={"format": "ini"}).status_code == 400
    assert client.get("/api/trials/99999/export").status_code == 404


def get_trial_config(env, trial_id):
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        return get_trial(conn, trial_id)["config"]
    finally:
        conn.close()


# ------------------------------------------------------------------ UI (A2/A8)

def test_ui_pages_render_with_vendored_plotly(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    experiment_id = client.post("/api/experiments", json={
        "name": "ui-exp", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": {"n_cpu_moe": {"type": "choice", "values": [0, 8]}},
    }).json()["experiment"]["id"]
    client.post(f"/api/experiments/{experiment_id}/start")
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        trials = list_trials(conn, experiment_id=experiment_id)
    finally:
        conn.close()

    builder = client.get("/ui/builder")
    assert builder.status_code == 200
    assert "Experiment builder" in builder.text
    assert 'value="bayesian"' in builder.text  # bayesian strategy option
    assert 'id="count-input"' in builder.text  # count field shared by random/bayesian
    assert 'id="min-vram-input"' in builder.text  # placement floor field
    assert 'id="prompt-tokens"' in builder.text  # read-tokens dropdown (bench -p)
    assert 'id="gen-tokens"' in builder.text  # generate-tokens field (bench -n)
    assert "factor: parts[2]" in builder.text  # log_int_range stores factor, not step

    experiment_page = client.get(f"/ui/experiments/{experiment_id}")
    assert experiment_page.status_code == 200
    assert "/static/vendor/plotly.min.js" in experiment_page.text  # vendored Plotly
    assert f"/ui/trials/{trials[0]['id']}" in experiment_page.text
    assert ">Delete</button>" in experiment_page.text  # DELETE /api/experiments/{id}
    assert "No objectives set" in experiment_page.text  # panel without objectives

    trial_page = client.get(f"/ui/trials/{trials[0]['id']}")
    assert trial_page.status_code == 200
    assert "Placement vs measured" in trial_page.text
    assert "/static/vendor/plotly.min.js" in trial_page.text

    dashboard = client.get("/ui")
    assert dashboard.status_code == 200
    assert "/ui/builder" in dashboard.text  # nav link
    assert f"/ui/experiments/{experiment_id}" in dashboard.text
    assert 'onclick="deleteExperiment(' in dashboard.text  # per-row delete button


def test_dashboard_alert_banner_renders_from_experiment_error(tmp_path):
    """The alert banner renders from the newest experiment error on page load
    (a live-only banner goes stale once the error is resolved) and the
    experiments table carries the status cell ids the experiment.status SSE
    handler updates in place."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    experiment_id = client.post("/api/experiments", json={
        "name": "banner-exp", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": {"n_cpu_moe": {"type": "choice", "values": [0, 8]}},
    }).json()["experiment"]["id"]
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        update_experiment(conn, experiment_id, {
            "status": "paused",
            "error": "experiment 1: ask failed (TypeError: boom)"})
    finally:
        conn.close()
    page = client.get("/ui")
    assert page.status_code == 200
    assert '<div id="alert-banner" hidden' not in page.text  # banner visible
    assert "ask failed (TypeError: boom)" in page.text
    assert f"/ui/experiments/{experiment_id}" in page.text  # banner links to it
    assert f'id="exp-status-{experiment_id}"' in page.text
    assert ">paused</td>" in page.text  # status cell renders the stored status


def test_experiment_page_shows_model_names(tmp_path):
    """The experiment page names its models next to the ids (path basename,
    models carry no name column), not bare numbers."""
    env = seed_env(tmp_path, with_trial=False)
    model_dir = tmp_path / "Gemma4-12B-QAT"
    model_dir.mkdir()
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        model_id = upsert_model(conn, {"path": str(model_dir)})
    finally:
        conn.close()
    client = make_client(env)
    experiment_id = client.post("/api/experiments", json={
        "name": "named-model", "model_ids": [model_id],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": {"n_cpu_moe": {"type": "choice", "values": [0, 8]}},
    }).json()["experiment"]["id"]
    page = client.get(f"/ui/experiments/{experiment_id}")
    assert page.status_code == 200
    assert f"{model_id} Gemma4-12B-QAT" in page.text


def test_optimal_panel_single_objective(tmp_path):
    """Panel surfaces the best completed trial by objective value
    (direction-aware, median-of-medians), linking it as "trial N"."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    experiment_id = client.post("/api/experiments", json={
        "name": "optimal-single", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": {"n_cpu_moe": {"type": "choice", "values": [0, 8]}},
        "objectives": [{"metric": "tg_tps", "direction": "maximize"}],
    }).json()["experiment"]["id"]
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        slow = insert_trial(conn, {"experiment_id": experiment_id,
                                   "status": "completed",
                                   "config": {"n_cpu_moe": 0}})
        fast = insert_trial(conn, {"experiment_id": experiment_id,
                                   "status": "completed",
                                   "config": {"n_cpu_moe": 8}})
        for trial_id, median in ((slow, 10.0), (fast, 50.0)):
            insert_measurement(conn, {"trial_id": trial_id, "module": "throughput",
                                      "metric": "tg_tps", "median": median, "n": 3,
                                      "samples": [], "samples_source": "aggregate",
                                      "tags": {}})
    finally:
        conn.close()

    page = client.get(f"/ui/experiments/{experiment_id}")
    assert page.status_code == 200
    assert "Optimal parameters" in page.text
    assert "Best by tg_tps (maximize)" in page.text
    # Panel-only markup (the trials table renders bare ids, not "trial N")
    assert f">trial {fast}</a>" in page.text
    assert f">trial {slow}</a>" not in page.text


def test_optimal_panel_multi_objective_pareto(tmp_path):
    """Multi-objective panel lists the stored Pareto front with a column per
    objective metric."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    experiment_id = client.post("/api/experiments", json={
        "name": "optimal-multi", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": {"n_cpu_moe": {"type": "choice", "values": [0, 8]}},
        "objectives": [{"metric": "tg_tps", "direction": "maximize"},
                       {"metric": "pp_tps", "direction": "maximize"}],
    }).json()["experiment"]["id"]
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        t1 = insert_trial(conn, {"experiment_id": experiment_id,
                                 "status": "completed",
                                 "config": {"n_cpu_moe": 0}})
        t2 = insert_trial(conn, {"experiment_id": experiment_id,
                                 "status": "completed",
                                 "config": {"n_cpu_moe": 8}})
        for trial_id, tg, pp in ((t1, 10.0, 90.0), (t2, 50.0, 10.0)):
            for metric, median in (("tg_tps", tg), ("pp_tps", pp)):
                insert_measurement(conn, {"trial_id": trial_id, "module": "throughput",
                                          "metric": metric, "median": median, "n": 3,
                                          "samples": [], "samples_source": "aggregate",
                                          "tags": {}})
        update_experiment(conn, experiment_id, {"pareto": [t1, t2]})
    finally:
        conn.close()

    page = client.get(f"/ui/experiments/{experiment_id}")
    assert page.status_code == 200
    assert "Optimal parameters" in page.text
    assert "Pareto front" in page.text
    assert f">trial {t1}</a>" in page.text
    assert f">trial {t2}</a>" in page.text


def test_dashboard_recent_trials_newest_first(tmp_path):
    """The Recent trials window holds the 20 newest trials: with more than 20
    rows the oldest falls out and the newest renders first."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    experiment_id = client.post("/api/experiments", json={
        "name": "recent-order", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": {"n_cpu_moe": {"type": "choice", "values": [0, 8]}},
    }).json()["experiment"]["id"]
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        ids = [insert_trial(conn, {"experiment_id": experiment_id,
                                   "config": {"i": i}}) for i in range(25)]
    finally:
        conn.close()
    page = client.get("/ui")
    assert page.status_code == 200
    # Full anchor markup: a bare id prefix ("/ui/trials/1") would also match
    # "/ui/trials/12" and make the absence check lie.
    assert f'/ui/trials/{ids[-1]}">{ids[-1]}</a>' in page.text
    assert f'/ui/trials/{ids[0]}">{ids[0]}</a>' not in page.text


def test_builder_prefill_from_experiment(tmp_path):
    """The experiment page's load-into-builder button lands on the builder
    pre-filled with the experiment's config (?from_experiment=N): name,
    space rows, modules, strategy count and objectives."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    experiment_id = client.post("/api/experiments", json={
        "name": "prefill-src", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": {"n_cpu_moe": {"type": "choice", "values": [0, 8]}},
        "strategy": {"type": "bayesian", "count": 12,
                     "validity": {"rule_set": "m5-v1",
                                  "rules": {"placement_floor": {"min_vram_mb": 14500}}}},
        "modules": ["server_latency"],
        "objectives": [{"metric": "tg_tps", "direction": "maximize"}],
        "n_prompt": 4096, "n_gen": 512,
    }).json()["experiment"]["id"]

    page = client.get(f"/ui/experiments/{experiment_id}")
    assert page.status_code == 200
    assert "Load config into builder" in page.text
    assert f"/ui/builder?from_experiment={experiment_id}" in page.text

    filled = client.get(f"/ui/builder?from_experiment={experiment_id}")
    assert filled.status_code == 200
    assert "function prefill(" in filled.text
    assert "prefill-src" in filled.text  # name blob reaches the page
    assert '"count": 12' in filled.text  # strategy blob reaches the page
    assert '"min_vram_mb": 14500' in filled.text  # floor rule reaches the page
    assert '"n_prompt": 4096' in filled.text  # token defaults reach the page
    assert '"n_gen": 512' in filled.text


def test_token_defaults_reach_every_trial_config(tmp_path):
    """Experiment-level n_prompt/n_gen (007) are injected into every queued
    trial config; an experiment without them leaves configs untouched (the
    runner keeps its own fallbacks)."""
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    space = {"n_cpu_moe": {"type": "fixed", "value": 0}}
    tokens_id = client.post("/api/experiments", json={
        "name": "with-tokens", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": space, "n_prompt": 4096, "n_gen": 512,
    }).json()["experiment"]["id"]
    plain_id = client.post("/api/experiments", json={
        "name": "plain", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "devices": ["ROCm0"],
        "space": space,
    }).json()["experiment"]["id"]
    client.post(f"/api/experiments/{tokens_id}/start")
    client.post(f"/api/experiments/{plain_id}/start")
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        tokens_trial = list_trials(conn, experiment_id=tokens_id)[0]["config"]
        plain_trial = list_trials(conn, experiment_id=plain_id)[0]["config"]
    finally:
        conn.close()
    assert tokens_trial["n_prompt"] == 4096
    assert tokens_trial["n_gen"] == 512
    assert "n_prompt" not in plain_trial and "n_gen" not in plain_trial

    assert client.get("/ui/builder?from_experiment=99999").status_code == 404


def test_experiment_page_unknown_404(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    assert client.get("/ui/experiments/99999").status_code == 404