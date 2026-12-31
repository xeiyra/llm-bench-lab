import os
import signal
import socket
import sys

import pytest
from fastapi.testclient import TestClient

import lbl.main as main_module
from fakes import make_stub_build, make_synthetic_model_dir
from lbl.config import Config
from lbl.core.meminfo import parse_meminfo
from lbl.main import SingleWorkerRefused, assert_single_worker, create_app


def make_client(tmp_path):
    return TestClient(create_app(Config(data_dir=tmp_path)))


MEMINFO_FIXTURE = (
    "MemTotal:       31935772 kB\n"
    "MemFree:         1048576 kB\n"
    "MemAvailable:   19264200 kB\n"
    "SwapTotal:      31935484 kB\n"
    "SwapFree:              0 kB\n"
    "Dirty:               123 kB\n"
)


def test_parse_meminfo():
    parsed = parse_meminfo(MEMINFO_FIXTURE)
    assert parsed["MemTotal"] == 31935772
    assert parsed["MemAvailable"] == 19264200
    assert parsed["SwapTotal"] == 31935484
    assert parsed["SwapFree"] == 0


def test_system_status(tmp_path):
    client = make_client(tmp_path)
    response = client.get("/api/system/status")
    assert response.status_code == 200
    body = response.json()
    assert body["hostname"] == socket.gethostname()
    assert body["cpu_cores"] == os.cpu_count()
    assert body["mem"]["total_kb"] == 31935772 or body["mem"]["total_kb"] > 0
    assert body["mem"]["available_kb"] > 0
    assert body["schema_version"] == 7  # 001 + 002 (M1) + 003_m2_trials (M2) + 004_m4_placement (M4) + 005_m5_pareto (M5) + 006_ask_error (M5) + 007_token_defaults
    assert body["config"]["default_build"] == ""
    assert body["config"]["default_devices"] == []
    assert body["config"]["vram_reserve_mb"] == 512
    assert "api_token" not in body["config"]


def test_ui_pages_render(tmp_path):
    client = make_client(tmp_path)
    dashboard = client.get("/ui")
    assert dashboard.status_code == 200
    assert "Dashboard" in dashboard.text
    assert "/static/vendor/htmx.min.js" in dashboard.text
    settings = client.get("/ui/settings")
    assert settings.status_code == 200
    assert "automatic" in settings.text


def test_new_install_is_scanned_once_at_start(tmp_path):
    make_stub_build(tmp_path / "llama.cpp" / "build")
    make_synthetic_model_dir(tmp_path / "models" / "one")
    config = Config(data_dir=tmp_path / "data", engines_dir=tmp_path / "llama.cpp",
                    model_roots=[tmp_path / "models"])
    with TestClient(create_app(config)) as client:
        assert [b["label"] for b in client.get("/api/builds").json()["builds"]] == ["build"]
        assert len(client.get("/api/models").json()["models"]) == 1
        assert "Your graphics card: AMD Radeon RX 6950 XT" in client.get("/").text

    # Something is recorded now, so another start leaves it alone.
    make_stub_build(tmp_path / "llama.cpp" / "later")
    with TestClient(create_app(config)) as client:
        assert len(client.get("/api/builds").json()["builds"]) == 1


def test_start_without_llama_cpp_or_models(tmp_path):
    config = Config(data_dir=tmp_path / "data", engines_dir=tmp_path / "none",
                    model_roots=[tmp_path / "none"])
    with TestClient(create_app(config)) as client:
        assert client.get("/").status_code == 200


def test_static_vendor_served(tmp_path):
    client = make_client(tmp_path)
    assert client.get("/static/vendor/htmx.min.js").status_code == 200
    assert client.get("/static/vendor/plotly.min.js").status_code == 200


def test_single_worker_ok(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["uvicorn", "lbl.main:app", "--port", "8310"])
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    assert_single_worker()


def test_refuse_under_supervisor_raises_when_not_uvicorn(monkeypatch):
    refusal = SingleWorkerRefused("nope")
    monkeypatch.setattr(main_module, "_under_uvicorn_supervisor", lambda: False)
    with pytest.raises(SingleWorkerRefused):
        main_module._refuse_under_supervisor(refusal)


@pytest.mark.skipif(os.name == "nt", reason="process groups; see test_hostos.py")
def test_refuse_under_supervisor_kills_group_under_uvicorn(monkeypatch):
    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(main_module, "_under_uvicorn_supervisor", lambda: True)
    monkeypatch.setattr(main_module.os, "killpg", lambda pgid, sig: calls.append((pgid, sig)))
    with pytest.raises(SingleWorkerRefused):
        main_module._refuse_under_supervisor(SingleWorkerRefused("nope"))
    assert calls == [(os.getpgrp(), signal.SIGKILL)]


def test_parent_cmdline_is_a_string():
    assert isinstance(main_module._parent_cmdline(), str)



def test_single_worker_refuses_uvicorn_workers(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["uvicorn", "lbl.main:app", "--workers", "2"])
    with pytest.raises(RuntimeError, match="single"):
        assert_single_worker()


def test_single_worker_refuses_workers_equals_form(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["uvicorn", "lbl.main:app", "--workers=3"])
    with pytest.raises(RuntimeError, match="single"):
        assert_single_worker()


def test_single_worker_refuses_web_concurrency(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["uvicorn", "lbl.main:app"])
    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    with pytest.raises(RuntimeError, match="WEB_CONCURRENCY=2"):
        assert_single_worker()


def test_single_worker_allows_web_concurrency_1(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["uvicorn", "lbl.main:app"])
    monkeypatch.setenv("WEB_CONCURRENCY", "1")
    assert_single_worker()


def test_create_app_refuses_multi_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    with pytest.raises(RuntimeError, match="single"):
        create_app(Config(data_dir=tmp_path))
