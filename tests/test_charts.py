"""Chart endpoint tests (plan-m4 A8): JSON shapes match SPEC §9.3 —
``{title, x:{label,unit,scale}, y:{...}, series:[{name, points:[{x,y,err_lo,
err_hi,meta}], style_hint}]}``, heatmap ``{x_values, y_values, z}`` with
``z[y][x]``; missing values explicit null, gaps never interpolated. Offline."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from lbl.db import connect
from lbl.db.repo import insert_measurement, insert_resource_samples, insert_trial
from lbl.main import create_app
from m2_support import seed_env


def make_client(env):
    return TestClient(create_app(env["config"]))


def seed_chart_env(tmp_path):
    """Experiment with 4 trials over a 2-param grid; only two measure tg_tps."""
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        grid = [(0, 0), (8, 0), (0, 1024), (8, 1024)]
        trial_ids = []
        for n_cpu_moe, moe_cache_mib in grid:
            trial_ids.append(insert_trial(conn, {
                "experiment_id": env["experiment_id"], "model_id": env["model_id"],
                "config": {"device": "ROCm0", "modules": ["throughput"],
                           "n_cpu_moe": n_cpu_moe, "moe_cache_mib": moe_cache_mib},
            }))
        # Measurements on the first two trials only.
        insert_measurement(conn, {
            "trial_id": trial_ids[0], "module": "throughput", "metric": "tg_tps",
            "context_depth": 4096, "unit": "t/s", "samples": [30.0, 30.2, 29.8],
            "samples_source": "raw", "n": 3, "mean": 30.0, "median": 30.0,
            "stddev": 0.2, "min": 29.8, "max": 30.2,
        })
        insert_measurement(conn, {
            "trial_id": trial_ids[1], "module": "throughput", "metric": "tg_tps",
            "context_depth": 4096, "unit": "t/s", "samples": [25.0],
            "samples_source": "raw", "n": 1, "mean": 25.0, "median": 25.0,
            "stddev": None, "min": 25.0, "max": 25.0,
        })
        # Resource samples: one gap (vram_used_mb None) + out-of-order insert.
        insert_resource_samples(conn, [
            {"trial_id": trial_ids[0], "t_offset_ms": 1000, "phase": "running",
             "vram_used_mb": 9000.0, "vram_free_mb": 7000.0,
             "ram_available_mb": 20000.0},
            {"trial_id": trial_ids[0], "t_offset_ms": 0, "phase": "loading",
             "vram_used_mb": None, "vram_free_mb": 16000.0,
             "ram_available_mb": 21000.0},
            {"trial_id": trial_ids[0], "t_offset_ms": 500, "phase": "loading",
             "vram_used_mb": 5000.0, "vram_free_mb": 11000.0,
             "ram_available_mb": None},
        ])
    finally:
        conn.close()
    return env, trial_ids


def test_depth_curve_shape_and_error_bars(tmp_path):
    env, trial_ids = seed_chart_env(tmp_path)
    client = make_client(env)
    body = client.get("/api/charts/depth-curve",
                      params={"experiment_id": env["experiment_id"],
                              "metric": "tg_tps"}).json()
    # §9.3 envelope.
    assert set(body) == {"title", "x", "y", "series"}
    assert body["x"] == {"label": "context_depth", "unit": "tokens", "scale": "linear"}
    assert body["y"]["label"] == "tg_tps"
    series = body["series"]
    assert len(series) == len(trial_ids)  # one series per trial
    first = next(s for s in series if s["name"] == f"trial {trial_ids[0]}")
    assert first["style_hint"] is None
    point = first["points"][0]
    assert set(point) == {"x", "y", "err_lo", "err_hi", "meta"}
    assert point["x"] == 4096 and point["y"] == 30.0
    # n > 1 -> err = mean ∓ stddev; n == 1 -> explicit null (never fabricated).
    assert point["err_lo"] == 29.8 and point["err_hi"] == 30.2
    assert point["meta"] == {"trial_id": trial_ids[0]}
    second = next(s for s in series if s["name"] == f"trial {trial_ids[1]}")
    assert second["points"][0]["err_lo"] is None
    assert second["points"][0]["err_hi"] is None
    # Trials without the metric: empty series, not an error.
    empty = next(s for s in series if s["name"] == f"trial {trial_ids[2]}")
    assert empty["points"] == []


def test_heatmap_axes_autodetect_and_explicit_nulls(tmp_path):
    env, trial_ids = seed_chart_env(tmp_path)
    client = make_client(env)
    body = client.get("/api/charts/heatmap",
                      params={"experiment_id": env["experiment_id"],
                              "metric": "tg_tps"}).json()
    # Axes: the two varying config keys in sorted order (device/modules excluded).
    assert body["x"]["label"] == "moe_cache_mib"
    assert body["y"]["label"] == "n_cpu_moe"
    # Axes span ALL trials; only measured combos carry values.
    assert body["x_values"] == [0, 1024]
    assert body["y_values"] == [0, 8]
    # z[y_idx][x_idx]: rows n_cpu_moe 0/8, cols moe_cache_mib 0/1024.
    assert body["z"] == [[30.0, None], [25.0, None]]
    assert body["title"] == "tg_tps heatmap (n_cpu_moe x moe_cache_mib)"


def test_heatmap_explicit_params_override(tmp_path):
    env, _ = seed_chart_env(tmp_path)
    client = make_client(env)
    body = client.get("/api/charts/heatmap", params={
        "experiment_id": env["experiment_id"], "metric": "tg_tps",
        "x_param": "n_cpu_moe", "y_param": "moe_cache_mib",
    }).json()
    assert body["x_values"] == [0, 8]
    assert body["y_values"] == [0, 1024]
    # z[y][x]: rows moe_cache_mib 0/1024, cols n_cpu_moe 0/8.
    assert body["z"] == [[30.0, 25.0], [None, None]]


def test_heatmap_requires_two_varying_axes(tmp_path):
    env = seed_env(tmp_path)  # one trial; device/modules are not axes -> 0 varying
    client = make_client(env)
    response = client.get("/api/charts/heatmap", params={
        "experiment_id": env["experiment_id"], "metric": "tg_tps"})
    assert response.status_code == 400


def test_heatmap_unknown_experiment_404(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    response = client.get("/api/charts/heatmap", params={
        "experiment_id": 99999, "metric": "tg_tps",
        "x_param": "a", "y_param": "b"})
    assert response.status_code == 404


def test_compare_bars_shape(tmp_path):
    env, trial_ids = seed_chart_env(tmp_path)
    client = make_client(env)
    body = client.get("/api/charts/compare-bars", params={
        "trial_ids": f"{trial_ids[0]},{trial_ids[1]}", "metric": "tg_tps"}).json()
    assert body["x"] == {"label": "trial_id", "unit": "", "scale": "category"}
    points = body["series"][0]["points"]
    assert [p["x"] for p in points] == trial_ids[:2]
    assert [p["y"] for p in points] == [30.0, 25.0]
    assert points[0]["err_lo"] is None and points[0]["err_hi"] is None
    assert points[0]["meta"]["device"] == "ROCm0"
    # Unknown trial -> 404; empty ids -> 400.
    assert client.get("/api/charts/compare-bars", params={
        "trial_ids": "99999", "metric": "tg_tps"}).status_code == 404
    assert client.get("/api/charts/compare-bars", params={
        "trial_ids": "", "metric": "tg_tps"}).status_code == 400


def test_resource_timeline_chronological_with_explicit_nulls(tmp_path):
    env, trial_ids = seed_chart_env(tmp_path)
    client = make_client(env)
    body = client.get("/api/charts/resource-timeline",
                      params={"trial_id": trial_ids[0]}).json()
    assert body["x"] == {"label": "t", "unit": "s", "scale": "linear"}
    vram = next(s for s in body["series"] if s["name"] == "vram_used_mb")
    xs = [p["x"] for p in vram["points"]]
    assert xs == [0.0, 0.5, 1.0]  # chronological despite repo latest-first order
    # The None column value stays an explicit null (gap drawn, not interpolated).
    ys = [p["y"] for p in vram["points"]]
    assert ys == [None, 5000.0, 9000.0]
    ram = next(s for s in body["series"] if s["name"] == "ram_available_mb")
    assert [p["y"] for p in ram["points"]] == [21000.0, None, 20000.0]
    assert body["series"][0]["points"][0]["meta"] == {"phase": "loading"}
    assert client.get("/api/charts/resource-timeline",
                      params={"trial_id": 99999}).status_code == 404