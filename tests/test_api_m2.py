"""M2 API + trial-page tests (plan-m2 A12/A13, deliverables 9+10).

Bare ``TestClient`` (no lifespan) so the queue worker never dequeues seeded
trials: these tests cover the HTTP surface only — trial detail/log-tail with
the truncation marker, the UI trial page render, the settings allowlist, the
explicit-click recovery hook (never automatic) and startup recovery/pidfile
handling in ``create_app``. Live queue behaviour is covered by test_queue.py
and the acceptance runs.
"""

import os
from pathlib import Path

from fastapi.testclient import TestClient

from lbl.api.trials import TRUNCATION_NEEDLE
from lbl.db import connect
from lbl.db.repo import get_trial, insert_trial, set_setting, update_trial
from lbl.main import create_app
from m2_support import seed_env, trial_log_path


def make_client(env):
    """App over the seeded db/config; create_app runs recovery + pidfile sync."""
    return TestClient(create_app(env["config"]))


def seed_trial(conn, env, **fields):
    row = {
        "experiment_id": env["experiment_id"], "model_id": env["model_id"],
        "config": {"device": "ROCm0", "modules": ["throughput"]},
    }
    row.update(fields)
    return insert_trial(conn, row)


# ------------------------------------------------------- A12 trial endpoints

def test_trial_detail_and_unknown_404(tmp_path):
    env = seed_env(tmp_path)
    client = make_client(env)
    body = client.get(f"/api/trials/{env['trial_id']}").json()
    assert body["trial"]["id"] == env["trial_id"]
    assert body["trial"]["status"] == "queued"
    assert body["measurements"] == []
    assert body["resource_samples"] == []
    assert client.get("/api/trials/999999").status_code == 404


def test_trial_log_tail_and_truncation_marker(tmp_path):
    env = seed_env(tmp_path)
    tid = env["trial_id"]
    log_path = trial_log_path(env["config"], tid)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        f"l1\nl2\n{TRUNCATION_NEEDLE} at 20 MiB]\nl4\nl5\n", encoding="utf-8")
    client = make_client(env)

    body = client.get(f"/api/trials/{tid}/log", params={"tail_lines": 2}).json()
    assert body["lines"] == ["l4", "l5"]  # last N lines only
    assert body["total_lines"] == 5
    assert body["truncated"] is True  # marker line present

    full = client.get(f"/api/trials/{tid}/log").json()  # default tail: all lines
    assert full["total_lines"] == 5
    assert full["lines"][2].startswith(TRUNCATION_NEEDLE)

    # existing trial without a log file: empty, not an error
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        bare = seed_trial(conn, env)
    finally:
        conn.close()
    empty = client.get(f"/api/trials/{bare}/log").json()
    assert empty["lines"] == [] and empty["total_lines"] == 0
    assert empty["truncated"] is False
    assert client.get("/api/trials/999999/log").status_code == 404


def test_trials_list_filters(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        queued = seed_trial(conn, env)
        cancelled = seed_trial(conn, env, status="cancelled")
    finally:
        conn.close()
    client = make_client(env)
    listed = client.get("/api/trials", params={
        "experiment_id": env["experiment_id"]}).json()["trials"]
    assert [t["id"] for t in listed] == [queued, cancelled]
    only_queued = client.get("/api/trials", params={"status": "queued"}).json()["trials"]
    assert [t["id"] for t in only_queued] == [queued]


def test_cancel_queued_trial_via_api(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        tid = seed_trial(conn, env)
    finally:
        conn.close()
    client = make_client(env)
    result = client.post(f"/api/trials/{tid}/cancel").json()
    assert result["status"] == "cancelled" and result["queued"] is True
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        assert get_trial(conn, tid)["status"] == "cancelled"
    finally:
        conn.close()
    assert client.post("/api/trials/999999/cancel").status_code == 404


def test_ui_trial_page_renders_config_commands_env_and_log_tail(tmp_path):
    env = seed_env(tmp_path)
    tid = env["trial_id"]
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        update_trial(conn, tid, {
            "status": "completed",
            "command_lines": ["llama-bench -m model.gguf -d 0 -p 512 -n 128"],
            "env_snapshot": {"GGML_NPU": "ROCm0", "chat_template_hash": "abc123"},
        })
    finally:
        conn.close()
    log_path = trial_log_path(env["config"], tid)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("prompt processing: 12.34 T/s\ngeneration: 56.78 T/s\n")
    client = make_client(env)

    resp = client.get(f"/ui/trials/{tid}")
    assert resp.status_code == 200
    html = resp.text
    for needle in ("ROCm0", "Config", "Command lines", "llama-bench",
                   "Env snapshot", "GGML_NPU", "chat_template_hash",
                   "Log tail", "prompt processing"):
        assert needle in html, f"missing {needle!r} in trial page"
    assert client.get("/ui/trials/999999").status_code == 404


# ----------------------------------------------------- A13 settings + recovery

def test_settings_empty_by_default(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    body = client.get("/api/settings").json()
    assert body["settings"] == {}
    assert body["recovery_hook_command"] == ""  # config default is empty
    # explicit click with no hook configured: nothing runs
    assert client.post("/api/system/recovery").json()["ran"] is False


def test_settings_put_allowlist_only(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    resp = client.put("/api/settings", json={"recovery_hook_command": "echo hi"})
    assert resp.status_code == 200
    assert resp.json()["settings"]["recovery_hook_command"] == "echo hi"
    assert client.get("/api/settings").json()["recovery_hook_command"] == "echo hi"
    # extra keys are rejected (SettingsPatch extra="forbid")
    assert client.put("/api/settings", json={"bogus": 1}).status_code == 422


def test_recovery_hook_never_runs_automatically(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    marker = tmp_path / "hook-ran"
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        set_setting(conn, "recovery_hook_command", f"touch {marker}")
        set_setting(conn, "needs_recovery", True)
    finally:
        conn.close()
    client = make_client(env)
    # startup, status and queue endpoints must not run the hook
    client.get("/api/system/status")
    client.get("/api/queue")
    client.post("/api/queue/resume")
    assert not marker.exists()
    assert client.get("/api/system/status").json()["machine_state"] == "needs_recovery"


def test_recovery_explicit_click_runs_hook_and_clears_flag(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        set_setting(conn, "needs_recovery", True)
    finally:
        conn.close()
    client = make_client(env)
    client.put("/api/settings", json={"recovery_hook_command": "echo recovered"})

    body = client.post("/api/system/recovery").json()
    assert body["ran"] is True
    assert body["outcome"]["exit_code"] == 0
    assert "recovered" in body["outcome"]["stdout_tail"]

    status = client.get("/api/system/status").json()
    assert status["needs_recovery"] is False  # exit 0 clears the flag
    assert status["machine_state"] == "ok"
    last = client.get("/api/settings").json()["settings"]["recovery_hook_last"]
    assert last["exit_code"] == 0
    assert last["command"] == "echo recovered"


def test_recovery_nonzero_exit_keeps_needs_recovery(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        set_setting(conn, "needs_recovery", True)
    finally:
        conn.close()
    client = make_client(env)
    client.put("/api/settings", json={"recovery_hook_command": "exit 3"})
    body = client.post("/api/system/recovery").json()
    assert body["ran"] is True and body["outcome"]["exit_code"] == 3
    status = client.get("/api/system/status").json()
    assert status["needs_recovery"] is True  # only exit 0 clears the flag
    assert status["machine_state"] == "needs_recovery"


# ------------------------------------- startup recovery + pidfile (create_app)

def test_startup_recovery_marks_live_trials_failed(tmp_path):
    env = seed_env(tmp_path)  # one queued trial
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        live = seed_trial(conn, env, status="running")
    finally:
        conn.close()
    client = make_client(env)  # create_app runs recovery synchronously
    detail = client.get(f"/api/trials/{live}").json()["trial"]
    assert detail["status"] == "failed"
    assert detail["failure_reason"] == "app_restart"
    # the queued sibling survives recovery untouched (no worker running)
    assert client.get(f"/api/trials/{env['trial_id']}").json()["trial"]["status"] == "queued"


def test_stale_pidfile_unlinked_and_rewritten(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    pidfile = Path(env["config"].data_dir) / "app.pid"
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    pidfile.write_text("999999\n", encoding="utf-8")  # stale pid, fake proc_root
    make_client(env)
    # cleanup unlinks (never kills) and the new instance writes its own pid
    assert pidfile.read_text().strip() == str(os.getpid())


def test_system_status_exposes_queue_lock_state_and_banner(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    status = client.get("/api/system/status").json()
    assert status["schema_version"] == 7  # 001 + 002 (M1) + 003_m2_trials (M2) + 004_m4_placement (M4) + 005_m5_pareto (M5) + 006_ask_error (M5) + 007_token_defaults
    assert status["machine_state"] == "ok"
    assert status["needs_recovery"] is False
    assert status["precondition_banner"] is None
    queue = status["queue"]
    assert queue["paused"] is False and queue["halted"] is False
    assert queue["gpu_lock"]["available"] is True
    assert queue["gpu_lock"]["holder"] is None

    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        tid = seed_trial(conn, env, status="failed",
                         failure_reason="precondition_failed",
                         failure_excerpt="llama-swap pid 178469 still running")
    finally:
        conn.close()
    banner = client.get("/api/system/status").json()["precondition_banner"]
    assert banner == {"trial_id": tid,
                      "detail": "llama-swap pid 178469 still running"}


def test_queue_pause_resume_endpoints(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    client = make_client(env)
    assert client.get("/api/queue").json()["paused"] is False
    assert client.post("/api/queue/pause").json()["paused"] is True
    assert client.post("/api/queue/resume").json()["paused"] is False