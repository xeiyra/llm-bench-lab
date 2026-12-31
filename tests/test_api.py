"""API + UI integration via TestClient (plan-m1 deliverable 8; A2-A6 offline).

Machine detection is monkeypatched to a canned row so these tests stay hermetic
and fast; live /proc, /sys, engines-dir and real-model behaviour is covered by
the acceptance runs (plan-m1 A2-A8), not here. Endpoints always get
explicit engines_dir/roots so no test touches the real engines or model dirs.
"""

import shutil
import sqlite3

import optuna
from fastapi.testclient import TestClient

import lbl.api.machines as machines_api
import lbl.services.machine as machine_service
import lbl.ui as ui_module
from fakes import make_stub_build, make_synthetic_model_dir
from lbl.api.experiments import _delete_optuna_study
from lbl.config import Config
from lbl.db import connect
from lbl.db.repo import insert_measurement, insert_resource_samples, insert_trial
from lbl.main import create_app

FAKE_MACHINE = {
    "hostname": "bench-host",
    "cpu": "AMD Ryzen 5 7600 6-Core Processor",
    "cpu_cores": 12,
    "gpu_name": "AMD Radeon RX 6950 XT",
    "gpu_pci_id": "0000:03:00.0",
    "vram_mb": 16368,
    "ram_mb": 31187,
    "swap_mb": 31186,
    "os": "CachyOS",
    "driver_info": {
        "gpu_vendor": "0x1002",
        "gpu_device": "0x73a5",
        "igpu": [{
            "card": "card1", "pci_id": "0000:13:00.0", "vendor": "0x1002",
            "device": "0x164e", "vendor_name": "AMD", "vram_bytes": 536870912,
        }],
        "kernel": "7.3.8-1-cachyos",
        "distribution": "CachyOS",
    },
}


def make_client(tmp_path):
    return TestClient(create_app(Config(data_dir=tmp_path)))


def patch_machine_detection(monkeypatch):
    """Patch all three call sites: machines API, builds API, dashboard UI."""

    def fake(drm_root=None):
        return dict(FAKE_MACHINE)

    monkeypatch.setattr(machines_api, "detect_machine", fake)
    monkeypatch.setattr(machine_service, "detect_machine", fake)
    monkeypatch.setattr(ui_module, "detect_machine", fake)
    # Build detection reads the processor name separately, to spot the iGPU.
    monkeypatch.setattr(machine_service, "read_cpu_model", lambda: FAKE_MACHINE["cpu"])


def test_machines_post_get_roundtrip(tmp_path, monkeypatch):
    patch_machine_detection(monkeypatch)
    client = make_client(tmp_path)

    created = client.post("/api/machines")
    assert created.status_code == 200
    machine = created.json()["machine"]
    assert machine["id"] == 1
    assert machine["hostname"] == "bench-host"

    again = client.post("/api/machines")
    assert again.json()["machine"]["id"] == 2  # machines are append-only history

    listing = client.get("/api/machines").json()["machines"]
    assert len(listing) == 2
    latest = listing[0]  # newest first
    assert latest["id"] == 2
    assert latest["driver_info"]["igpu"][0]["card"] == "card1"  # JSON decoded


def test_builds_detect_roundtrip(tmp_path, monkeypatch):
    patch_machine_detection(monkeypatch)
    engines = tmp_path / "engines"
    make_stub_build(engines / "build-foo", layout="bin")
    make_stub_build(engines / "builds" / "bar", layout="flat",
                    libs=("libggml-blas.so",))
    client = make_client(tmp_path)

    detected = client.post("/api/builds/detect", json={"engines_dir": str(engines)})
    assert detected.status_code == 200
    body = detected.json()
    assert body["count"] == 2
    machine_id = body["machine_id"]
    assert machine_id >= 1

    by_label = {b["label"]: b for b in body["builds"]}
    foo = by_label["build-foo"]
    assert foo["build_flags"]["layout"] == "bin"
    assert foo["backend"] == "rocm"
    assert foo["git_commit"] == "451ada150"
    assert foo["version_string"] == "1.2.0-dev (build 13385, commit 451ada150)"
    assert foo["machine_id"] == machine_id
    bar = by_label["bar"]
    assert bar["build_flags"]["layout"] == "flat"
    assert bar["backend"] == "cpu"
    assert bar["bin_dir"] == bar["lib_dir"] == str(engines / "builds" / "bar")

    # devices JSON carries the iGPU flags (A2 offline counterpart)
    devices = {d["device"]: d for d in foo["devices"]}
    assert devices["ROCm0"]["is_igpu"] is False
    assert devices["ROCm1"]["is_igpu"] is True
    assert devices["Vulkan0"]["is_igpu"] is False
    assert devices["Vulkan1"]["is_igpu"] is True
    assert devices["BLAS"]["is_igpu"] is False

    listing = client.get("/api/builds").json()["builds"]
    assert [b["label"] for b in listing] == ["bar", "build-foo"]  # ordered by label
    assert listing[1]["id"] == foo["id"]


def test_detect_prunes_stale_builds(tmp_path, monkeypatch):
    """Detect replaces the engines-dir inventory: a build whose directory is
    gone is pruned, but a build still referenced by an experiment is kept, and
    a build registered outside the scan scope is never touched."""
    patch_machine_detection(monkeypatch)
    engines = tmp_path / "engines"
    make_stub_build(engines / "build-foo", layout="bin")
    make_stub_build(engines / "build-gone", layout="bin")
    make_stub_build(engines / "build-referenced", layout="bin")
    outside = make_stub_build(tmp_path / "outside", layout="bin")
    client = make_client(tmp_path)

    detected = client.post("/api/builds/detect", json={"engines_dir": str(engines)})
    assert detected.status_code == 200
    by_label = {b["label"]: b for b in detected.json()["builds"]}
    referenced_id = by_label["build-referenced"]["id"]

    # register a build outside the scan scope, and an experiment that keeps
    # build-referenced alive
    assert client.post("/api/builds", json={"root_dir": str(outside)}).status_code == 200
    created = client.post("/api/experiments", json={
        "name": "refs-referenced", "build_id": referenced_id})
    assert created.status_code == 200

    # both referenced and gone builds lose their directories
    shutil.rmtree(engines / "build-gone")
    shutil.rmtree(engines / "build-referenced")

    again = client.post("/api/builds/detect", json={"engines_dir": str(engines)})
    assert again.status_code == 200
    body = again.json()
    assert body["pruned"] == ["build-gone"]
    assert body["kept_referenced"] == ["build-referenced"]
    assert {b["label"] for b in body["builds"]} == {"build-foo"}

    listing = [b["label"] for b in client.get("/api/builds").json()["builds"]]
    assert listing == ["build-foo", "build-referenced", "outside"]


def test_builds_post_single_and_errors(tmp_path):
    build = make_stub_build(tmp_path / "solo", layout="bin")
    client = make_client(tmp_path)

    ok = client.post("/api/builds", json={"root_dir": str(build)})
    assert ok.status_code == 200
    row = ok.json()["build"]
    assert row["label"] == "solo"
    assert row["machine_id"] is None  # no machine captured yet

    again = client.post("/api/builds", json={"root_dir": str(build)})
    assert again.json()["build"]["id"] == row["id"]  # upsert keyed by label

    empty = tmp_path / "empty"
    empty.mkdir()
    assert client.post("/api/builds", json={"root_dir": str(empty)}).status_code == 400
    assert client.post("/api/builds", json={"root_dir": "/no/such/dir"}).status_code == 400


def test_models_scan_and_hash_roundtrip(tmp_path, needs_links):
    model_dir = make_synthetic_model_dir(tmp_path / "models" / "testmodel-Q2_K_XL")
    client = make_client(tmp_path)

    # scan the parent: walk mode finds the model dir and never descends into ngram/
    scanned = client.post("/api/models/scan", json={"roots": [str(tmp_path / "models")]})
    assert scanned.status_code == 200
    body = scanned.json()
    assert body["count"] == 1
    model = body["models"][0]
    assert model["arch"] == "testarch"
    assert model["quant"] == "Q2_K_XL"
    assert model["is_moe"] is True
    assert model["shard_paths"] == [str(model_dir / "m-00001-of-00002.gguf")]
    assert {s["kind"] for s in model["sidecar_files"]} == {"mmproj", "ple_ngram"}
    assert len(model["metadata"]["provided_hashes"]) == 3
    assert model["sha256"] is None

    model_id = model["id"]
    hashed = client.post(f"/api/models/{model_id}/hash")
    assert hashed.status_code == 200
    assert hashed.json()["source"] == "provided"
    assert hashed.json()["sha256"] == (
        model["metadata"]["provided_hashes"]["m-00001-of-00002.gguf"]
    )

    assert client.post(f"/api/models/{model_id}/hash").json()["source"] == "cached"

    stored = client.get("/api/models").json()["models"][0]
    assert stored["sha256"] == hashed.json()["sha256"]

    # single-dir POST upserts the same row (keyed by path)
    single = client.post("/api/models", json={"path": str(model_dir)})
    assert single.status_code == 200
    assert single.json()["model"]["id"] == model_id

    empty = tmp_path / "empty-model"
    empty.mkdir()
    assert client.post("/api/models", json={"path": str(empty)}).status_code == 400
    assert client.post("/api/models/999/hash").status_code == 404


def test_experiments_roundtrip(tmp_path):
    build = make_stub_build(tmp_path / "expbuild", layout="bin")
    client = make_client(tmp_path)
    build_id = client.post("/api/builds", json={"root_dir": str(build)}).json()["build"]["id"]

    created = client.post("/api/experiments", json={
        "name": "baseline", "build_id": build_id, "devices": ["ROCm0"],
    })
    assert created.status_code == 200
    experiment = created.json()["experiment"]
    assert experiment["id"] >= 1
    assert experiment["build_id"] == build_id
    assert experiment["devices"] == ["ROCm0"]

    listed = client.get("/api/experiments").json()["experiments"]
    assert len(listed) == 1
    assert listed[0]["build_id"] == build_id  # A5: persisted build + devices
    assert listed[0]["devices"] == ["ROCm0"]

    patched = client.patch(
        f"/api/experiments/{experiment['id']}",
        json={"devices": ["ROCm0", "Vulkan0"], "description": "two devices"},
    )
    assert patched.status_code == 200
    assert patched.json()["experiment"]["devices"] == ["ROCm0", "Vulkan0"]
    assert patched.json()["experiment"]["description"] == "two devices"

    assert client.post("/api/experiments", json={"name": "bad", "build_id": 999}).status_code == 404
    assert client.patch("/api/experiments/999", json={"name": "x"}).status_code == 404
    assert client.patch(f"/api/experiments/{experiment['id']}", json={}).status_code == 400


def test_delete_experiment_cascade(tmp_path):
    build = make_stub_build(tmp_path / "expbuild", layout="bin")
    client = make_client(tmp_path)
    build_id = client.post("/api/builds", json={"root_dir": str(build)}).json()["build"]["id"]
    experiment_id = client.post("/api/experiments", json={
        "name": "to-delete", "build_id": build_id}).json()["experiment"]["id"]

    conn = connect(tmp_path / "lbl.db")
    try:
        trial_a = insert_trial(conn, {"experiment_id": experiment_id,
                                      "status": "completed"})
        # rerun child references the parent: the delete order must not trip FKs
        insert_trial(conn, {"experiment_id": experiment_id, "status": "completed",
                            "rerun_of_trial_id": trial_a})
        insert_measurement(conn, {"trial_id": trial_a, "module": "throughput",
                                  "metric": "tg_tps", "median": 1.0, "n": 3,
                                  "samples": [], "samples_source": "aggregate",
                                  "tags": {}})
        insert_resource_samples(conn, [{"trial_id": trial_a, "t_offset_ms": 0,
                                        "phase": "bench", "vram_used_mb": 100.0}])
    finally:
        conn.close()

    deleted = client.delete(f"/api/experiments/{experiment_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": experiment_id}
    assert experiment_id not in [e["id"] for e in
                                 client.get("/api/experiments").json()["experiments"]]

    conn = connect(tmp_path / "lbl.db")
    try:
        for table in ("trials", "measurements", "resource_samples"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    finally:
        conn.close()

    assert client.delete("/api/experiments/999").status_code == 404


def test_delete_refuses_active_trials(tmp_path):
    build = make_stub_build(tmp_path / "expbuild", layout="bin")
    client = make_client(tmp_path)
    build_id = client.post("/api/builds", json={"root_dir": str(build)}).json()["build"]["id"]
    experiment_id = client.post("/api/experiments", json={
        "name": "busy", "build_id": build_id}).json()["experiment"]["id"]

    conn = connect(tmp_path / "lbl.db")
    try:
        insert_trial(conn, {"experiment_id": experiment_id})  # queued = active
    finally:
        conn.close()

    refused = client.delete(f"/api/experiments/{experiment_id}")
    assert refused.status_code == 409
    assert experiment_id in [e["id"] for e in
                             client.get("/api/experiments").json()["experiments"]]


def test_delete_optuna_study_guarded(tmp_path):
    """Study cleanup on delete: a missing db or study is skipped, an existing
    study (bayesian runs only) is removed."""
    config = Config(data_dir=tmp_path)
    _delete_optuna_study(config, 7)  # no optuna.db yet: must not raise
    optuna.create_study(study_name="exp-7",
                        storage=f"sqlite:///{tmp_path / 'optuna.db'}",
                        direction="maximize")
    _delete_optuna_study(config, 7)
    conn = sqlite3.connect(tmp_path / "optuna.db")
    try:
        assert conn.execute("SELECT COUNT(*) FROM studies").fetchone()[0] == 0
    finally:
        conn.close()


def test_ui_pages_render_with_data(tmp_path, monkeypatch, needs_links):
    patch_machine_detection(monkeypatch)
    engines = tmp_path / "engines"
    make_stub_build(engines / "build-foo", layout="bin")
    make_synthetic_model_dir(tmp_path / "models" / "testmodel-Q2_K_XL")
    client = make_client(tmp_path)

    client.post("/api/builds/detect", json={"engines_dir": str(engines)})
    client.post("/api/models/scan", json={"roots": [str(tmp_path / "models")]})

    dashboard = client.get("/ui")
    assert dashboard.status_code == 200
    assert "bench-host" in dashboard.text
    assert "card1" in dashboard.text  # iGPU card recorded separately

    models_page = client.get("/ui/models")
    assert models_page.status_code == 200
    assert "testmodel-Q2_K_XL" in models_page.text
    assert "ple_ngram" in models_page.text  # sidecar kind rendered
    assert "mmproj" in models_page.text
    assert "Q2_K_XL" in models_page.text
    assert "testarch" in models_page.text
    assert "Scan roots" in models_page.text  # POST /api/models/scan button
    assert "Add model" in models_page.text   # POST /api/models button

    builds_page = client.get("/ui/builds")
    assert builds_page.status_code == 200
    assert "build-foo" in builds_page.text
    assert "1.2.0-dev" in builds_page.text
    assert "iGPU" in builds_page.text  # ROCm1/Vulkan1 flagged
    assert "ROCm0" in builds_page.text  # resolved default device (iGPU excluded)
    assert "Detect builds" in builds_page.text  # POST /api/builds/detect button