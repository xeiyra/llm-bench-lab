"""Queue tests (plan-m2 A10/A11, deliverables 4+7): GPU lock mutual exclusion
and crash release, pause/resume semantics, batch grouping, halting on
needs_recovery / precondition break (watchdog), cancel paths and startup
pidfile cleanup (never kills). The runner is stubbed except for the lock
serialization test, which uses the real LocalRunner over a fake slow bench."""

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from lbl.core import hostos
from lbl.db import connect
from lbl.db.repo import (
    create_experiment,
    get_experiment,
    get_trial,
    insert_trial,
    set_setting,
    update_experiment,
    update_trial,
)
from lbl.runner import queue as queue_module
from lbl.runner.base import TrialResult, utcnow
from lbl.runner.gpu_lock import GpuLock, cleanup_stale_pidfile
from lbl.runner.queue import QueueService
from lbl.services.events import EventBus
from m2_support import make_runner, seed_env


class StubLock:
    def __init__(self):
        self.holder = None
        self._free = True

    def available(self):
        return self._free

    def acquire(self, holder):
        self._free = False
        self.holder = holder

    def release(self):
        self._free = True
        self.holder = None


class StubRunner:
    """Queue-facing runner stub: records calls, optionally gates/blocks.

    Mirrors the real runner's DB contract — the trial row moves to ``running``
    when execution starts and to its terminal status when it returns — so the
    queue's cancel/state logic observes real statuses, not stale ``queued``."""

    def __init__(self, *, failure: tuple[str, str] | None = None):
        self.calls: list[int] = []
        self.batches: list[list[int]] = []
        self.cancelled: list[int] = []
        self.gate: asyncio.Event | None = None
        self.gpu_lock = StubLock()
        self.process_scan = lambda: []
        self.active_pids: set[int] = set()
        self.failure = failure  # (status, reason) for run_trial results
        self.db_path: Path | None = None  # set by make_queue

    def bind_loop(self, loop):
        pass

    def _persist(self, trial_id: int, fields: dict) -> None:
        if self.db_path is None:
            return
        conn = connect(self.db_path)
        try:
            update_trial(conn, trial_id, fields)
        finally:
            conn.close()

    async def _finish(self, tid: int) -> TrialResult:
        """Resolve one trial's outcome after the (optional) gate, persisting it."""
        if tid in self.cancelled:
            self._persist(tid, {"status": "cancelled", "failure_reason": "cancelled",
                                "finished_at": utcnow()})
            return TrialResult(trial_id=tid, status="cancelled", failure_reason="cancelled")
        if self.failure is not None:
            self._persist(tid, {"status": self.failure[0], "failure_reason": self.failure[1],
                                "finished_at": utcnow()})
            return TrialResult(trial_id=tid, status=self.failure[0],
                               failure_reason=self.failure[1], failure_excerpt="stub")
        self._persist(tid, {"status": "completed", "finished_at": utcnow()})
        return TrialResult(trial_id=tid, status="completed")

    async def run_trial(self, trial, on_event):
        tid = int(trial["id"])
        self._persist(tid, {"status": "running", "started_at": utcnow()})
        self.calls.append(tid)
        if self.gate is not None:
            await self.gate.wait()
        return await self._finish(tid)

    async def run_batch(self, trials, on_event):
        ids = [int(t["id"]) for t in trials]
        for tid in ids:
            self._persist(tid, {"status": "running", "started_at": utcnow()})
        self.batches.append(ids)
        if self.gate is not None:
            await self.gate.wait()
        return [await self._finish(tid) for tid in ids]

    def cancel(self, trial_id):
        self.cancelled.append(int(trial_id))


class RaisingRunner(StubRunner):
    """StubRunner variant whose run_trial/run_batch raise RuntimeError before
    persisting terminal statuses (the runner-bug path: _run_group's except
    guard -> _fail_group). Trials matching raise_for raise; others run normally.
    """

    def __init__(self, *, raise_for=None, **kwargs):
        super().__init__(**kwargs)
        self.raise_for = raise_for  # predicate(trial) -> bool

    async def run_trial(self, trial, on_event):
        tid = int(trial["id"])
        self._persist(tid, {"status": "running", "started_at": utcnow()})
        self.calls.append(tid)
        if self.raise_for is None or self.raise_for(trial):
            raise RuntimeError(f"runner boom on trial {tid}")
        return await self._finish(tid)

    async def run_batch(self, trials, on_event):
        ids = [int(t["id"]) for t in trials]
        for tid in ids:
            self._persist(tid, {"status": "running", "started_at": utcnow()})
        self.batches.append(ids)
        if self.raise_for is None or any(self.raise_for(t) for t in trials):
            raise RuntimeError("batch boom")
        return [await self._finish(tid) for tid in ids]


async def _await(predicate, timeout=30.0):
    # Generous: a busy CI machine needed more than 5 s. Only a failure waits this long.
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return False


def _trial_status(config, trial_id) -> str:
    conn = connect(Path(config.data_dir) / "lbl.db")
    try:
        trial = get_trial(conn, trial_id)
        return trial["status"] if trial else "missing"
    finally:
        conn.close()


@pytest.fixture(autouse=True)
def fast_queue(monkeypatch):
    monkeypatch.setattr(queue_module, "POLL_INTERVAL_S", 0.05)
    monkeypatch.setattr(queue_module, "WATCHDOG_INTERVAL_S", 0.05)


def make_queue(env, stub=None):
    stub = stub or StubRunner()
    db_path = Path(env["config"].data_dir) / "lbl.db"
    stub.db_path = db_path  # the stub persists trial rows like the real runner
    bus = EventBus()
    queue = QueueService(env["config"], db_path, stub, events=bus)
    return queue, stub, bus


def _alerts(bus):
    return [e["data"] for e in bus.replay() if e["type"] == "system.alert"]


# ------------------------------------------------------------------ A11 pause

def test_pause_finishes_current_then_stops_dequeuing(tmp_path):
    # Two trials in DIFFERENT experiments: they never batch, so the queue runs
    # them one at a time and pause semantics are observable.
    env = seed_env(tmp_path, with_trial=False)
    from lbl.db.repo import create_experiment
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        id_a = insert_trial(conn, {
            "experiment_id": env["experiment_id"], "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["throughput"]},
        })
        exp_b = create_experiment(conn, {
            "name": "exp-b", "description": "", "model_ids": [env["model_id"]],
            "build_id": env["build_id"], "modules": ["throughput"], "devices": ["ROCm0"],
        })
        id_b = insert_trial(conn, {
            "experiment_id": exp_b, "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["throughput"]},
        })
    finally:
        conn.close()

    async def main():
        queue, stub, _ = make_queue(env)
        stub.gate = asyncio.Event()
        queue.start()
        assert await _await(lambda: stub.calls == [id_a])  # trial A dequeued
        queue.pause()
        stub.gate.set()  # let A finish (pause semantics: current completes)
        assert await _await(lambda: _trial_status(env["config"], id_a) == "completed")
        await asyncio.sleep(0.2)  # grace: B must NOT be dequeued while paused
        assert stub.calls == [id_a]
        assert _trial_status(env["config"], id_b) == "queued"
        queue.resume()
        assert await _await(lambda: stub.calls == [id_a, id_b])
        assert await _await(lambda: _trial_status(env["config"], id_b) == "completed")
        await queue.stop()

    asyncio.run(main())


# ------------------------------------------------------- queue batching rules

def test_next_group_batches_throughput_only_same_experiment(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        a = insert_trial(conn, {
            "experiment_id": env["experiment_id"], "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["throughput"], "n_gpu_layers": 16},
        })
        b = insert_trial(conn, {
            "experiment_id": env["experiment_id"], "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["throughput"], "n_gpu_layers": 32},
        })
        insert_trial(conn, {  # server module: never batched, breaks the group
            "experiment_id": env["experiment_id"], "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["server_latency"]},
        })
    finally:
        conn.close()
    queue, _, _ = make_queue(env)
    group = [int(t["id"]) for t in queue._next_group()]
    assert group == [a, b]  # the throughput pair batches; c forms its own group


def test_next_group_server_module_runs_alone(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        s = insert_trial(conn, {
            "experiment_id": env["experiment_id"], "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["server_latency"]},
        })
    finally:
        conn.close()
    queue, _, _ = make_queue(env)
    group = [int(t["id"]) for t in queue._next_group()]
    assert group == [s]  # server-module trials are never batched


# ---------------------------------------------------- runner-bug path (QW-2)

def test_runner_raise_fails_group_and_queue_survives(tmp_path):
    # QW-2: a runner bug (run_trial/run_batch raising) fails the whole group as
    # failed/other with a "runner error:" excerpt, emits queue.state, and the
    # worker proceeds to the next group — the queue stays alive.
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        a1 = insert_trial(conn, {  # group 1: exp A throughput pair -> batches
            "experiment_id": env["experiment_id"], "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["throughput"], "n_gpu_layers": 16},
        })
        a2 = insert_trial(conn, {
            "experiment_id": env["experiment_id"], "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["throughput"], "n_gpu_layers": 32},
        })
        exp_b = create_experiment(conn, {
            "name": "exp-b", "description": "", "model_ids": [env["model_id"]],
            "build_id": env["build_id"], "modules": ["throughput"], "devices": ["ROCm0"],
        })
        b1 = insert_trial(conn, {  # group 2: exp B must still run after the bug
            "experiment_id": exp_b, "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["throughput"]},
        })
    finally:
        conn.close()

    async def main():
        stub = RaisingRunner(
            raise_for=lambda t: int(t["experiment_id"]) == int(env["experiment_id"]))
        queue, stub, bus = make_queue(env, stub)
        queue.start()
        # group 1 (a1, a2) batches; the batch runner raises mid-run
        assert await _await(lambda: _trial_status(env["config"], a1) == "failed")
        assert await _await(lambda: _trial_status(env["config"], a2) == "failed")
        conn = connect(Path(env["config"].data_dir) / "lbl.db")
        try:
            for tid in (a1, a2):
                trial = get_trial(conn, tid)
                assert trial["failure_reason"] == "other"
                assert trial["failure_excerpt"].startswith("runner error:")
        finally:
            conn.close()
        assert any(e["type"] == "queue.state" for e in bus.replay())
        # the worker proceeds: group 2 (b1) runs normally and completes
        assert await _await(lambda: _trial_status(env["config"], b1) == "completed")
        await queue.stop()

    asyncio.run(main())


# ------------------------------------------------------- halting (A4/A5 link)

def test_needs_recovery_halts_queue_with_alert(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        set_setting(conn, "needs_recovery", True)
        id_a = insert_trial(conn, {
            "experiment_id": env["experiment_id"], "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["throughput"]},
        })
        # a queued sibling in another experiment: the halt must pause it.
        # Both experiments get the "running" status enqueue produces when it
        # queues trials — _halt only pauses experiments with active trials.
        update_experiment(conn, env["experiment_id"], {"status": "running"})
        exp_b = create_experiment(conn, {
            "name": "exp-b", "description": "", "model_ids": [env["model_id"]],
            "build_id": env["build_id"], "modules": ["throughput"], "devices": ["ROCm0"],
        })
        update_experiment(conn, exp_b, {"status": "running"})
        insert_trial(conn, {
            "experiment_id": exp_b, "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["throughput"]},
        })
    finally:
        conn.close()

    async def main():
        queue, stub, bus = make_queue(env)
        queue.start()
        assert await _await(lambda: stub.calls == [id_a])
        assert await _await(lambda: queue.halted)
        alerts = _alerts(bus)
        assert any(a["kind"] == "needs_recovery" for a in alerts)
        conn2 = connect(Path(env["config"].data_dir) / "lbl.db")
        try:
            assert get_experiment(conn2, exp_b)["status"] == "paused"
        finally:
            conn2.close()
        await queue.stop()

    asyncio.run(main())


def test_precondition_failure_halts_queue(tmp_path):
    env = seed_env(tmp_path)

    async def main():
        queue, stub, bus = make_queue(env, StubRunner(
            failure=("failed", "precondition_failed")))
        queue.start()
        assert await _await(lambda: stub.calls == [env["trial_id"]])
        assert await _await(lambda: queue.halted)
        assert any(a["kind"] == "precondition" for a in _alerts(bus))
        await queue.stop()

    asyncio.run(main())


def test_watchdog_halts_on_midrun_precondition_break(tmp_path):
    env = seed_env(tmp_path)

    async def main():
        queue, stub, bus = make_queue(env)
        stub.gate = asyncio.Event()
        # a foreign llama-server appears mid-run (detection only, never killed)
        stub.process_scan = lambda: [{"pid": 4242,
                                     "cmdline": "llama-server -m foreign.gguf"}]
        queue.start()
        assert await _await(lambda: stub.calls == [env["trial_id"]])
        assert await _await(lambda: queue.halted)
        alerts = _alerts(bus)
        assert any(a["kind"] == "precondition" and "4242" in a["message"]
                   for a in alerts)
        # pause semantics: the current trial still completes
        stub.gate.set()
        assert await _await(lambda: _trial_status(env["config"], env["trial_id"]) == "completed")
        assert stub.cancelled == []  # nothing was killed/cancelled
        await queue.stop()

    asyncio.run(main())


# ------------------------------------------------------------------ cancel

def test_cancel_queued_and_running_trials(tmp_path):
    env = seed_env(tmp_path, with_trial=False)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        queued = insert_trial(conn, {
            "experiment_id": env["experiment_id"], "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["throughput"]},
        })
    finally:
        conn.close()

    async def main():
        queue, stub, _ = make_queue(env)
        stub.gate = asyncio.Event()
        queue.start()
        # queued trial cancelled without a runner call
        result = queue.cancel_trial(queued)
        assert result["status"] == "cancelled" and result["queued"] is True
        assert _trial_status(env["config"], queued) == "cancelled"
        assert stub.calls == []
        # running trial: runner.cancel is invoked (the runner kills the group)
        conn2 = connect(Path(env["config"].data_dir) / "lbl.db")
        try:
            running = insert_trial(conn2, {
                "experiment_id": env["experiment_id"], "model_id": env["model_id"],
                "config": {"device": "ROCm0", "modules": ["throughput"]},
            })
        finally:
            conn2.close()
        assert await _await(lambda: running in stub.calls)
        result = queue.cancel_trial(running)
        assert result["status"] == "cancelling"
        assert stub.cancelled == [running]
        stub.gate.set()
        await queue.stop()

    asyncio.run(main())


# ------------------------------------------------------- GPU lock (A10)

def test_gpu_lock_mutual_exclusion_and_holder(tmp_path):
    lock_path = tmp_path / "gpu.lock"
    lock_a, lock_b = GpuLock(lock_path), GpuLock(lock_path)

    async def main():
        await lock_a.acquire({"trial_id": 1, "pid": os.getpid()})
        assert not lock_a.available()
        assert lock_a.holder == {"trial_id": 1, "pid": os.getpid()}
        assert not lock_b.try_acquire({"trial_id": 2})  # second trial waits
        lock_a.release()
        assert lock_a.available()
        assert lock_b.try_acquire({"trial_id": 2, "pid": os.getpid()})
        lock_b.release()
        assert lock_a.available()

    asyncio.run(main())


def test_lock_released_when_holder_process_dies(tmp_path):
    # flock releases automatically when the holding process dies: a crashed
    # app never wedges the queue (SPEC 5.4).
    lock_path = tmp_path / "gpu.lock"
    code = (
        "import os, time\n"
        "from lbl.core import hostos\n"
        f"fd = os.open({str(lock_path)!r}, os.O_RDWR | os.O_CREAT)\n"
        "hostos.lock_file(fd, blocking=True)\n"
        "time.sleep(30)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code])
    try:
        assert _await_sync(lambda: not GpuLock(lock_path).available(), 5.0)
        proc.kill()
        proc.wait(timeout=5)
        assert _await_sync(lambda: GpuLock(lock_path).available(), 5.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def _await_sync(predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_second_trial_waits_for_lock_and_queue_proceeds(tmp_path):
    # Real runner over a slow fake bench: trial B waits for the GPU lock while
    # A runs; cancelling A releases the lock and B proceeds (A8 + A10 link).
    env = seed_env(tmp_path, bench_scenario="slow")
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        trial_b = insert_trial(conn, {
            "experiment_id": env["experiment_id"], "model_id": env["model_id"],
            "config": {"device": "ROCm0", "modules": ["throughput"]},
        })
    finally:
        conn.close()
    runner = make_runner(env["config"])

    def noop(event_type, data):
        pass

    def invocation_count():
        if not env["invocation_log"].exists():
            return 0
        return len(env["invocation_log"].read_text().splitlines())

    async def main():
        task_a = asyncio.create_task(runner.run_trial({"id": env["trial_id"]}, noop))
        assert await _await(lambda: bool(runner.active_pids))
        pid_a = next(iter(runner.active_pids))
        assert not runner.gpu_lock.available()  # lock held for the trial
        assert runner.gpu_lock.holder["trial_id"] == env["trial_id"]
        task_b = asyncio.create_task(runner.run_trial({"id": trial_b}, noop))
        await asyncio.sleep(0.3)
        # B is waiting on the lock: one live child, one bench invocation
        assert runner.active_pids == {pid_a}
        assert invocation_count() == 1
        runner.cancel(env["trial_id"])
        assert (await task_a).status == "cancelled"
        # lock released -> B launches (its own process group); the pid appears
        # at spawn, the invocation lands when the child's python starts, so
        # poll for the log line instead of assuming it is already there
        assert await _await(lambda: len(runner.active_pids) == 1)
        pid_b = next(iter(runner.active_pids))
        assert pid_b != pid_a
        assert await _await(lambda: invocation_count() == 2)
        runner.cancel(trial_b)
        assert (await task_b).status == "cancelled"
        assert not runner.active_pids

    asyncio.run(main())


# ------------------------------------------------- pidfile cleanup (A11)

def test_stale_pidfile_unlinked_never_killed(tmp_path):
    proc_root = str(tmp_path / "proc")
    pidfile = tmp_path / "app.pid"

    # dead pid -> unlinked
    dead = _dead_pid()
    pidfile.write_text(f"{dead}\n")
    result = cleanup_stale_pidfile(pidfile, proc_root=proc_root)
    assert result["killed"] is False and result["action"].startswith("unlinked")
    assert not pidfile.exists()

    # live pid whose cmdline does NOT carry the marker -> unlinked, not killed
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        pidfile.write_text(f"{proc.pid}\n")
        result = cleanup_stale_pidfile(pidfile, proc_root="/proc")
        assert result["killed"] is False and result["action"].startswith("unlinked")
        assert proc.poll() is None  # still alive: never acted on
    finally:
        proc.kill()
        proc.wait(timeout=5)

    # live pid carrying the marker -> kept (another lab instance)
    proc2 = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", "lbl-fake"])
    try:
        pidfile.write_text(f"{proc2.pid}\n")
        result = cleanup_stale_pidfile(pidfile, proc_root="/proc")
        assert result["killed"] is False and result["action"].startswith("kept")
        assert pidfile.exists()
    finally:
        proc2.kill()
        proc2.wait(timeout=5)


def _dead_pid() -> int:
    for pid in range(999999, 900000, -1):
        if not hostos.pid_alive(pid):
            return pid
    raise RuntimeError("no dead pid found")


# ------------------------------------------------------------------ settle

def _settle_env(tmp_path):
    """One grid experiment (created) for the _sync settle tests. Returns
    ``(env, queue, conn, exp_id)``; the caller closes ``conn``."""
    env = seed_env(tmp_path, with_trial=False)
    queue, _, _ = make_queue(env)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    exp_id = create_experiment(conn, {
        "name": "settle-test", "model_ids": [env["model_id"]],
        "build_id": env["build_id"], "modules": ["throughput"],
        "devices": ["ROCm0"],
        "space": {"n_batch": {"type": "choice", "values": [1024, 2048, 4096]}},
        "strategy": {"type": "grid"},
        "objectives": [{"metric": "tg_tps", "direction": "maximize"}],
    })
    return env, queue, conn, exp_id


def _add_trial(conn, exp_id, env, status, reason=None):
    return insert_trial(conn, {
        "experiment_id": exp_id, "model_id": env["model_id"], "status": status,
        "failure_reason": reason,
        "config": {"device": "ROCm0", "modules": ["throughput"]},
    })


def test_sync_settles_running_to_completed_when_halted_and_no_pending(tmp_path):
    """User-reported staleness: a batch group fails together (all trials
    terminal, active == 0) while the queue is halted — the experiment must
    settle out of "running" instead of staying there forever."""
    env, queue, conn, exp_id = _settle_env(tmp_path)
    try:
        update_experiment(conn, exp_id, {"status": "running"})
        for _ in range(3):
            _add_trial(conn, exp_id, env, "failed", "precondition_failed")
        queue.halted = True
        queue._sync_experiment(conn, exp_id)
        assert get_experiment(conn, exp_id)["status"] == "completed"
    finally:
        conn.close()


def test_sync_settles_created_with_terminal_trials(tmp_path):
    """A created experiment whose trials were queued while halted and then
    failed was started and its work is done: it settles out of "created"."""
    env, queue, conn, exp_id = _settle_env(tmp_path)
    try:
        for _ in range(2):
            _add_trial(conn, exp_id, env, "failed", "precondition_failed")
        queue.halted = True
        queue._sync_experiment(conn, exp_id)
        assert get_experiment(conn, exp_id)["status"] == "completed"
    finally:
        conn.close()


def test_sync_keeps_created_without_trials(tmp_path):
    """A never-started created experiment (no trials) stays created."""
    env, queue, conn, exp_id = _settle_env(tmp_path)
    try:
        queue.halted = True
        queue._sync_experiment(conn, exp_id)
        assert get_experiment(conn, exp_id)["status"] == "created"
    finally:
        conn.close()


def test_sync_marks_created_with_queued_trials_paused_when_halted(tmp_path):
    """Created + queued trials + halted queue: work is pending but blocked, so
    the experiment reads "paused" (the resume affordance), not a stale
    "created"."""
    env, queue, conn, exp_id = _settle_env(tmp_path)
    try:
        _add_trial(conn, exp_id, env, "queued")
        queue.halted = True
        queue._sync_experiment(conn, exp_id)
        assert get_experiment(conn, exp_id)["status"] == "paused"
    finally:
        conn.close()


def test_sync_idle_settles_stale_created_record(tmp_path):
    """_sync_idle syncs "created" experiments too, so a stale created record
    settles on the next idle pass (e.g. right after a restart)."""
    env, queue, conn, exp_id = _settle_env(tmp_path)
    try:
        _add_trial(conn, exp_id, env, "failed", "precondition_failed")
    finally:
        conn.close()
    queue.halted = True
    queue._sync_idle()  # opens its own connection
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        assert get_experiment(conn, exp_id)["status"] == "completed"
    finally:
        conn.close()