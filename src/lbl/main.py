"""App factory and module-level ASGI app (SPEC §2.1).

One uvicorn worker only: the file lock, in-process telemetry/SSE buffers and
SQLite write patterns assume a single process. :func:`assert_single_worker`
refuses to start otherwise.

External binds (SPEC §9.1, audit D1): ``bind_host != "127.0.0.1"`` requires
``LBL_API_TOKEN`` — :func:`assert_auth_configured` refuses a tokenless
external bind at startup, and every route then requires the bearer header.
The loopback default is unchanged (no auth).

Failure mode under uvicorn's multi-worker supervisor: a worker that raises at
import exits 1, and the supervisor restart-loops it forever (uvicorn only
treats exit code 3 as a startup failure, and even then its parent exits 0 —
verified with uvicorn 0.58). So the module-level refusal prints the message
and takes the process group down when running under a uvicorn supervisor,
which makes the attempt fail loudly and non-zero. Anywhere else (tests,
embedding, single process) the refusal is a plain raised exception.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles

from .api import router as api_router
from .config import Config, load_config
from .core import hostos
from .db import bootstrap, connect
from .db.repo import recover_running_trials
from .runner.gpu_lock import cleanup_stale_pidfile, write_pidfile
from .runner.local import LocalRunner
from .runner.queue import QueueService
from .services.builds import scan_if_empty
from .services.events import EventBus
from .ui import router as ui_router
from .ui.beginner import router as beginner_router

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SingleWorkerRefused(RuntimeError):
    """The app refuses to run with more than one worker (SPEC 2.1)."""


class AuthMisconfigured(RuntimeError):
    """The app refuses to start with an external bind and no API token (SPEC 9.1)."""


def _workers_from_argv(argv: list[str]) -> int | None:
    """Read a ``--workers``/``-w`` value from a uvicorn-style argv, if present."""
    for i, arg in enumerate(argv):
        if arg in ("-w", "--workers") and i + 1 < len(argv):
            value = argv[i + 1]
        elif arg.startswith("--workers="):
            value = arg.split("=", 1)[1]
        else:
            continue
        try:
            return int(value)
        except ValueError:
            continue
    return None


def assert_single_worker() -> None:
    """Refuse to run with more than one worker (uvicorn ``--workers`` or WEB_CONCURRENCY)."""
    offenders: list[str] = []
    argv_workers = _workers_from_argv(sys.argv)
    if argv_workers is not None and argv_workers > 1:
        offenders.append(f"uvicorn --workers {argv_workers}")
    web_concurrency = os.environ.get("WEB_CONCURRENCY", "").strip()
    if web_concurrency.isdigit() and int(web_concurrency) > 1:
        offenders.append(f"WEB_CONCURRENCY={web_concurrency}")
    if offenders:
        raise SingleWorkerRefused(
            "llm-bench-lab requires exactly ONE uvicorn worker (the GPU file "
            "lock, in-process telemetry/SSE buffers and SQLite write patterns assume a "
            f"single process). Refusing to start with: {', '.join(offenders)}."
        )


def _binds_outside_loopback(cfg: Config) -> bool:
    """True when bound outside the 127.0.0.1 default — the one predicate both
    the startup fail-fast and the bearer enforcement key off (SPEC 9.1)."""
    return cfg.bind_host != "127.0.0.1"


def assert_auth_configured(cfg: Config) -> None:
    """Refuse to start bound outside loopback without a usable API token (SPEC 9.1)."""
    if _binds_outside_loopback(cfg) and not (cfg.api_token or "").strip():
        raise AuthMisconfigured(
            f"bind_host {cfg.bind_host!r} is outside 127.0.0.1, so every request "
            "requires an 'Authorization: Bearer <token>' header, but no API token "
            "is set. Set LBL_API_TOKEN in the environment (env-only secret), or "
            "bind 127.0.0.1 (the loopback default, no auth). Refusing to start."
        )


def _parent_cmdline() -> str:
    try:
        raw = Path(f"/proc/{os.getppid()}/cmdline").read_bytes()
    except OSError:
        return hostos.process_cmdline(os.getppid())
    return raw.decode("utf-8", "replace").replace("\x00", " ")


def _under_uvicorn_supervisor() -> bool:
    return "uvicorn" in _parent_cmdline()


def _first_scan(cfg: Config, db_path: str) -> None:
    """Never stops the start: the Builds and Models pages can scan again."""
    try:
        conn = connect(db_path)
        try:
            scan_if_empty(conn, cfg)
        finally:
            conn.close()
    except Exception:
        logging.getLogger("uvicorn.error").exception(
            "could not look for llama.cpp builds and models")


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Queue worker starts with the app; shutdown cancels the current trial
    (no orphans) and removes the pidfile. A new install is scanned first."""
    await asyncio.to_thread(_first_scan, app.state.config, app.state.db_path)
    queue = app.state.queue
    queue.start()
    try:
        yield
    finally:
        await queue.stop()
        pidfile = Path(app.state.config.data_dir) / "app.pid"
        pidfile.unlink(missing_ok=True)


def _refuse_under_supervisor(refusal: RuntimeError) -> None:
    """End a refused multi-worker attempt non-zero instead of restart-looping."""
    if not _under_uvicorn_supervisor():
        raise refusal
    print(str(refusal), file=sys.stderr, flush=True)
    try:
        hostos.kill_supervisor()
    except OSError:
        pass
    raise refusal


def require_bearer(request: Request) -> None:
    """App-level dependency (SPEC 9.1, audit D1): require ``Authorization:
    Bearer <LBL_API_TOKEN>``; 401 on missing or mismatched (constant-time
    compare). Installed only on external binds; loopback is unchanged even
    when a token is set. Browsers do not send an Authorization header on
    navigation, so browser use of /ui from outside needs a reverse proxy
    injecting the header; the API is the reachable surface there (D1-a
    scopes no login mechanism)."""
    expected = request.app.state.config.api_token or ""
    scheme, _, presented = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(
            presented.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="missing or invalid bearer token")


def create_app(config: Config | None = None) -> FastAPI:
    cfg = config if config is not None else load_config()
    assert_single_worker()
    assert_auth_configured(cfg)  # SPEC 9.1 / D1: loud, before any side effects

    data_dir = Path(cfg.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "lbl.db"
    conn = connect(db_path)
    try:
        bootstrap(conn)
        # Startup recovery (SPEC 5.4): trials left in a live status by a dead
        # app become failed(app_restart). Nothing is killed here.
        recover_running_trials(conn)
    finally:
        conn.close()

    # Pidfile for crash forensics: a stale one (dead pid or cmdline mismatch)
    # is unlinked, never acted on; a live matching instance is kept (A11).
    pidfile = data_dir / "app.pid"
    cleanup_stale_pidfile(pidfile, proc_root=cfg.proc_root)
    write_pidfile(pidfile)

    # SPEC 9.1 (audit D1): external binds require the bearer on every included
    # route (API, UI, SSE, recovery); app-level dependencies leave mounted
    # /static + /docs inert. Loopback posture unchanged (no auth).
    dependencies = [Depends(require_bearer)] if _binds_outside_loopback(cfg) else []
    app = FastAPI(title="llm-bench-lab", version="0.1.0", lifespan=_lifespan,
                  dependencies=dependencies)
    app.state.config = cfg
    app.state.db_path = str(db_path)
    app.state.events = EventBus()
    app.state.recovery_running = False

    runner = LocalRunner(cfg, db_path)
    app.state.runner = runner
    app.state.queue = QueueService(cfg, db_path, runner, events=app.state.events)

    app.include_router(api_router, prefix="/api")
    app.include_router(ui_router)
    app.include_router(beginner_router)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


app: FastAPI
try:
    app = create_app()
except (SingleWorkerRefused, AuthMisconfigured) as refusal:
    _refuse_under_supervisor(refusal)
