"""What start.sh and start.ps1 run (lbl.launch). The app is never started."""

from __future__ import annotations

import http.server
import os
import threading

import pytest

from lbl import launch


@pytest.fixture
def start(tmp_path, monkeypatch, capsys):
    """Run ``main`` in an empty folder; gives what uvicorn got and the output."""
    monkeypatch.chdir(tmp_path)
    # Set first, so that what main() writes is undone after the test.
    monkeypatch.setenv("LBL_BIND_PORT", "")
    monkeypatch.delenv("LBL_BIND_PORT")
    monkeypatch.setattr(launch, "look", lambda url: "none")
    monkeypatch.setattr(launch, "_open_page", lambda url: None)
    monkeypatch.setattr(launch, "_open_when_ready", lambda url: None)
    started = {}
    monkeypatch.setattr(launch.uvicorn, "run", lambda app, **options: started.update(options))

    def run(*argv):
        started.clear()
        launch.main(list(argv))
        return dict(started), capsys.readouterr().out

    return run


def test_default_address(start):
    options, out = start()
    assert options == {"host": "127.0.0.1", "port": 8310, "workers": 1}
    assert "http://127.0.0.1:8310" in out


def test_port_beats_the_config_file(start, tmp_path):
    (tmp_path / "config.toml").write_text("bind_port = 9100\n")
    assert start()[0]["port"] == 9100
    options, out = start("--port", "9000")
    assert options["port"] == 9000 and "http://127.0.0.1:9000" in out
    assert os.environ["LBL_BIND_PORT"] == "9000"


@pytest.mark.parametrize("argv", [["--port", "0"], ["--port", "65536"], ["--port", "abc"],
                                  ["--prot", "9000"]])
def test_wrong_arguments_are_refused(start, argv):
    with pytest.raises(SystemExit) as stopped:
        start(*argv)
    assert stopped.value.code == 2


def test_never_a_second_one_on_the_same_data(start, tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "app.pid").write_text("4242\n")
    monkeypatch.setattr(launch, "cmdline_of", lambda pid, root: "python -m lbl.launch")
    with pytest.raises(SystemExit, match="already running on another port"):
        start("--port", "9000")
    monkeypatch.setattr(launch, "cmdline_of", lambda pid, root: "")  # it is gone
    assert start("--port", "9000")[0]["port"] == 9000


def test_a_used_port(start, monkeypatch):
    monkeypatch.setattr(launch, "look", lambda url: "app")
    options, out = start("--port", "9000")
    assert not options and "Already running: http://127.0.0.1:9000" in out
    monkeypatch.setattr(launch, "look", lambda url: "other")
    with pytest.raises(SystemExit, match="Another program uses port 9000"):
        start("--port", "9000")


@pytest.mark.parametrize("status, body, answer", [
    (200, b"<title>llm-bench-lab</title>", "app"),
    (200, b"something else", "other"),
    (404, b"llm-bench-lab", "other"),
])
def test_look_tells_the_app_from_other_programs(status, body, answer):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}"
        assert launch.look(url) == answer
        server.shutdown()
    assert launch.look(url) == "none"
