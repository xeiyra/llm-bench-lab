"""What start.sh and start.ps1 run: read ``--port``, start the app and open
its page."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

from .config import load_config
from .core import hostos
from .runner.gpu_lock import cmdline_of, read_pidfile


def _port(text: str) -> int:
    if not text.isdecimal() or not 1 <= int(text) <= 65535:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number from 1 to 65535")
    return int(text)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="start.ps1" if hostos.IS_WINDOWS else "./start.sh", allow_abbrev=False,
        description="Start llm-bench-lab and open it in the browser. Stop it with Ctrl+C.")
    parser.add_argument("--port", type=_port, metavar="NUMBER",
                        help="default: bind_port in config.toml, or 8310")
    return parser.parse_args(argv)


def look(url: str) -> str:
    """``app``: this app answers there. ``none``: nothing does. ``other``:
    another program does."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=5) as response:
            return "app" if b"llm-bench-lab" in response.read() else "other"
    except urllib.error.HTTPError:
        return "other"
    except OSError:
        return "none"
    except Exception:
        return "other"


def running_pid(data_dir: Path, proc_root: str) -> int | None:
    """The app that already uses this data folder, on whatever port."""
    pid = read_pidfile(data_dir / "app.pid")
    if pid is None or pid == os.getpid() or "lbl" not in cmdline_of(pid, proc_root):
        return None
    return pid


def _open_page(url: str) -> None:
    if hostos.IS_WINDOWS or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        webbrowser.open(url)


def _open_when_ready(url: str) -> None:
    while look(url) != "app":
        time.sleep(1)
    _open_page(url)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        config = load_config()
    except Exception as exc:
        sys.exit(f"config.toml cannot be read: {exc}")
    host, port = config.bind_host, args.port or config.bind_port
    url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}"

    state = look(url)
    if state == "app":
        print(f"Already running: {url}")
        _open_page(url)
        return
    # A second one would mark the first one's measurement as failed.
    if pid := running_pid(Path(config.data_dir), config.proc_root):
        sys.exit(f"llm-bench-lab is already running on another port (process {pid}). Stop "
                 "it first (Ctrl+C in its terminal).")
    if state == "other":
        sys.exit(f"Another program uses port {port}. Choose another number with --port, or "
                 "set bind_port in config.toml.")

    os.environ["LBL_BIND_PORT"] = str(port)  # the app shows its settings from here
    print(f"Starting. The page is {url} (the first start takes a little longer). "
          "Stop with Ctrl+C.", flush=True)
    threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run("lbl.main:app", host=host, port=port, workers=1)


if __name__ == "__main__":
    main()
