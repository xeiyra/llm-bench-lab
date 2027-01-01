"""The simple search run by the queue (plan-simple-mode phase 5).

Real queue, database, gate and placement estimate over a synthesized MoE+MTP
model; the runner is a stub that invents each trial's speed and memory. One
test goes through the real LocalRunner and the fake llama-server instead.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fakes import write_gguf
from lbl.benchmarks import measurement_row
from lbl.db import connect
from lbl.db.repo import (
    get_experiment,
    insert_measurement,
    insert_resource_samples,
    list_trials,
    recover_running_trials,
    update_experiment,
    update_trial,
    upsert_model,
)
from lbl.main import create_app
from lbl.runner import lifecycle, local
from lbl.runner import queue as queue_module
from lbl.runner.base import TrialResult, utcnow
from lbl.runner.queue import QueueService
from lbl.services.events import EventBus
from lbl.services.experiments import create_simple_experiment, review_configs
from lbl.services.llamaswap import split_command
from lbl.services.models import scan_model_dir
from lbl.validity import validate_config
from m2_support import (
    DEVICE_TABLE,
    full_capabilities,
    make_runner,
    seed_build,
    seed_env,
)
from test_queue import StubRunner

LAYERS = 8
VRAM_MB = 16368  # DEVICE_TABLE's ROCm0

NEW_START = {
    "n_gpu_layers": "all", "flash_attn": "on", "type_k": "q8_0", "type_v": "q8_0",
    "n_batch": 1024, "n_ubatch": 1024, "n_ctx": 16384, "n_cpu_moe": 2,
    "moe_cache_mib": 1024, "spec_type": "draft-mtp", "spec_draft_n_max": 4,
    "spec_draft_p_min": 0.2,
}
CURRENT_CMD = ("/path/to/llama-server -m /path/to/models/model.gguf --port ${PORT} "
               "-c 16384 -ngl 99 -fa on -b 1024 -ub 1024 --n-cpu-moe 2 "
               "--spec-type draft-mtp --spec-draft-n-max 4")


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(queue_module, "POLL_INTERVAL_S", 0.01)


def write_model(model_dir: Path) -> None:
    model_dir.mkdir(exist_ok=True)
    meta = {
        "general.architecture": "testarch",
        "testarch.block_count": LAYERS,
        "testarch.context_length": 65536,
        "testarch.attention.head_count_kv": 2,
        "testarch.attention.key_length": 128,
        "testarch.attention.value_length": 128,
        "testarch.expert_count": 8,
        "testarch.expert_used_count": 2,
        "testarch.nextn_predict_layers": 1,
    }
    tensors = [("token_embd.weight", [256, 100], 0, b"\0" * 102400)]
    tensors += [(f"blk.{i}.ffn_up_exps.weight", [512, 256], 14, b"\2" * 512)
                for i in range(LAYERS)]
    tensors.append((f"blk.{LAYERS - 1}.nextn_proj.weight", [256, 256], 14, b"\4" * 1024))
    write_gguf(model_dir / "model.gguf", meta, tensors)


def make_search(tmp_path: Path, *, start: dict[str, Any] | None = None,
                new_model: bool = True, quick: bool = False,
                capabilities: dict | None = None,
                vram_band: dict[str, float] | None = None,
                vram_limit_mb: int | None = None,
                config_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    env = seed_env(tmp_path, with_trial=False, config_overrides=config_overrides)
    config = env["config"]
    (tmp_path / "proc" / "meminfo").write_text("MemTotal:       32000000 kB\n")
    write_model(tmp_path / "moe")
    conn = connect(Path(config.data_dir) / "lbl.db")
    try:
        model_id = upsert_model(conn, scan_model_dir(tmp_path / "moe"))
        build_id = (env["build_id"] if capabilities is None else
                    seed_build(conn, env["build_root"], label="less",
                               capabilities=capabilities))
        env["experiment_id"] = create_simple_experiment(
            conn, config, name="simple", build_id=build_id, model_id=model_id,
            device="ROCm0", start=NEW_START if start is None else start,
            new_model=new_model, quick=quick, vram_band=vram_band,
            vram_limit_mb=vram_limit_mb)
    finally:
        conn.close()
    return env


def settings_of(trial: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in trial["config"].items() if k not in ("device", "modules")}


def speed(settings: dict[str, Any], **outcome: Any) -> dict[str, Any]:
    """The default invented machine: best offload 5, batch 512 a bit faster."""
    score = (20 + abs(settings.get("n_cpu_moe", 0) - 5)
             - (1 if settings.get("n_batch") == 512 else 0))
    return {"score": score, "vram": 2000, "ram": 8000, **outcome}


class SearchRunner(StubRunner):
    """Writes what the real runner would: status, the step_s row and telemetry."""

    def __init__(self, machine=speed):
        super().__init__()
        self.machine = machine
        self.ran: list[dict[str, Any]] = []
        self.hold_at: int | None = None  # call number that waits for self.gate

    async def run_trial(self, trial, on_event):
        tid = int(trial["id"])
        self._persist(tid, {"status": "running", "started_at": utcnow()})
        self.calls.append(tid)
        self.ran.append(settings_of(trial))
        if self.hold_at == len(self.calls):
            while not (self.gate.is_set() or tid in self.cancelled):
                await asyncio.sleep(0.01)
        if tid in self.cancelled:
            return await self._finish(tid)
        outcome = self.machine(self.ran[-1])
        status = outcome.get("status", "completed")
        reason = outcome.get("reason")
        conn = connect(self.db_path)
        try:
            update_trial(conn, tid, {"status": status, "failure_reason": reason,
                                     "vram_baseline_mb": outcome.get("baseline"),
                                     "finished_at": utcnow()})
            if status == "completed":
                # Speeds that add up to the score, roughly: faster steps, faster model.
                speeds = {"step_s": (outcome["score"], "s"),
                          "pp_tps": (3548 * 2 / outcome["score"], "tok/s"),
                          "tg_tps": (1858 * 2 / outcome["score"], "tok/s")}
                for metric, (value, unit) in speeds.items():
                    insert_measurement(conn, {"trial_id": tid, **measurement_row(
                        module="agent_replay", metric=metric, context_depth=None,
                        concurrency=None, unit=unit, samples=[value], samples_source="raw")})
            insert_resource_samples(conn, [{
                "trial_id": tid, "t_offset_ms": 0, "vram_used_mb": VRAM_MB - outcome["vram"],
                "ram_available_mb": outcome["ram"]}])
        finally:
            conn.close()
        return TrialResult(trial_id=tid, status=status, failure_reason=reason)


def new_queue(env, stub: StubRunner) -> QueueService:
    stub.db_path = Path(env["config"].data_dir) / "lbl.db"
    return QueueService(env["config"], stub.db_path, stub, events=EventBus())


def read(env) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        return (get_experiment(conn, env["experiment_id"]),
                list_trials(conn, experiment_id=env["experiment_id"]))
    finally:
        conn.close()


async def until(predicate, timeout: float = 30.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


def status(env) -> str:
    return read(env)[0]["status"]


def finish(env, stub: SearchRunner) -> dict[str, Any]:
    """Start the search, run it to the end, return the stored verdict."""
    async def main():
        queue = new_queue(env, stub)
        queue.start()
        queue.enqueue_simple(env["experiment_id"])
        await until(lambda: status(env) == "completed")
        await queue.stop()

    asyncio.run(main())
    return read(env)[0]["strategy"]["verdict"]


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory):
    """``(settings run, verdict)`` of one undisturbed search for a new model."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(queue_module, "POLL_INTERVAL_S", 0.01)
        env = make_search(tmp_path_factory.mktemp("plain"))
        stub = SearchRunner()
        verdict = finish(env, stub)
    return stub.ran, verdict


def test_new_model_whole_search(tmp_path):
    env = make_search(tmp_path)

    def machine(settings):
        if settings["n_batch"] == 2048:  # fastest, but breaks the VRAM limit
            return speed(settings, score=1, vram=100)
        return speed(settings)

    stub = SearchRunner(machine)
    verdict = finish(env, stub)
    experiment, trials = read(env)
    assert experiment["error"] is None and experiment["finished_at"]
    assert verdict["kind"] == "use"
    assert (verdict["settings"]["n_cpu_moe"], verdict["settings"]["n_batch"]) == (5, 512)
    assert verdict["score"] == 19
    assert all(t["status"] == "completed" and t["config"]["modules"] == ["agent_replay"]
               for t in trials)
    assert len(trials) <= 32
    # The starting point ran twice and finalists three more times: no dedupe.
    assert stub.ran[0] == stub.ran[1] == NEW_START
    assert stub.ran.count(NEW_START) == 5
    assert len({t["config_hash"] for t in trials}) < len(trials)


def test_existing_model_over_the_limit_today(tmp_path):
    """The current entry leaves 200 MiB and uses strings and ``-ngl 99``."""
    env = make_search(tmp_path, start=split_command(CURRENT_CMD)["settings"],
                      new_model=False)

    def machine(settings):
        tighter = settings["n_batch"] == 2048
        return speed(settings, vram=150 if tighter else 200,
                     **({"score": 1} if tighter else {}))

    stub = SearchRunner(machine)
    verdict = finish(env, stub)
    assert stub.ran[0]["n_ctx"] == 16384 and stub.ran[0]["n_cpu_moe"] == 2
    assert verdict["kind"] == "switch"
    assert (verdict["settings"]["n_cpu_moe"], verdict["settings"]["n_batch"]) == (5, 512)
    assert all(t["status"] == "completed" for t in read(env)[1])


def test_budgets_are_stored_and_not_tighter_than_today(tmp_path):
    env = make_search(tmp_path, new_model=False,
                      start={**NEW_START, "n_ctx": "65536", "n_batch": "1024"})
    strategy = read(env)[0]["strategy"]
    assert strategy["model"] == {"n_layers": LAYERS, "is_moe": True, "has_mtp": True}
    assert strategy["start"]["n_ctx"] == 65536
    assert strategy["vram_total_mb"] == VRAM_MB
    assert strategy["budgets"]["vram_budget_mb"] == VRAM_MB - 512


def test_current_settings_estimated_over_budget_still_run(tmp_path):
    """A 368 MiB budget: nothing new fits, but what runs today sets the limit."""
    tight = {"vram_reserve_mb": VRAM_MB - 368}
    env = make_search(tmp_path / "current", new_model=False, config_overrides=tight)
    assert read(env)[0]["strategy"]["budgets"]["vram_budget_mb"] > 368
    verdict = finish(env, SearchRunner())
    assert verdict["kind"] == "switch"
    assert all(t["status"] == "completed" for t in read(env)[1])

    env = make_search(tmp_path / "new", config_overrides=tight)
    assert finish(env, SearchRunner())["kind"] == "nothing_worked"
    assert read(env)[1] == []  # ruled out by the estimate, so no trial


def test_memory_choice_scales_the_budget(tmp_path):
    env = make_search(tmp_path, vram_band={"min_pct": 90, "max_pct": 95})
    budgets = read(env)[0]["strategy"]["budgets"]
    assert budgets["vram_budget_mb"] == pytest.approx((VRAM_MB - 512) * 0.95)
    assert budgets["vram_floor_mb"] == pytest.approx((VRAM_MB - 512) * 0.90)


def test_vram_limit_caps_the_budget_before_the_memory_choice(tmp_path):
    env = make_search(tmp_path / "new", vram_limit_mb=8000, vram_band={"max_pct": 90})
    strategy = read(env)[0]["strategy"]
    assert strategy["vram_limit_mb"] == 8000
    assert strategy["budgets"]["vram_budget_mb"] == pytest.approx(7200)
    env = make_search(tmp_path / "high", vram_limit_mb=VRAM_MB * 2)
    assert read(env)[0]["strategy"]["budgets"]["vram_budget_mb"] == VRAM_MB - 512


@pytest.mark.parametrize("new_model", [True, False])
def test_settings_that_used_more_than_the_limit_never_win(tmp_path, new_model):
    """Batch 512 is fastest but the model itself takes 8,500 MiB with it. The
    1,000 MiB other programs hold do not count against the model."""
    def machine(settings):
        used = 8500 if settings["n_batch"] == 512 else 7900
        return speed(settings, baseline=1000, vram=VRAM_MB - 1000 - used)

    def chosen(folder, limit):
        env = make_search(tmp_path / folder, new_model=new_model, vram_limit_mb=limit)
        settings = finish(env, SearchRunner(machine))["settings"]
        return settings["n_cpu_moe"], settings["n_batch"]

    assert chosen("free", None) == (5, 512)
    assert chosen("limited", 8000) == (5, 1024)


def test_restart_continues_with_the_same_trial(tmp_path, uninterrupted):
    env = make_search(tmp_path)
    ran, verdict = uninterrupted

    async def until_trial(number: int) -> tuple[QueueService, SearchRunner]:
        stub = SearchRunner()
        stub.gate, stub.hold_at = asyncio.Event(), number
        queue = new_queue(env, stub)
        queue.start()
        await until(lambda: len(stub.calls) == number)
        return queue, stub

    async def main():
        stub = SearchRunner()
        stub.gate, stub.hold_at = asyncio.Event(), 5
        queue = new_queue(env, stub)
        queue.start()
        queue.enqueue_simple(env["experiment_id"])
        await until(lambda: len(stub.calls) == 5)
        await queue.stop()  # a clean shutdown cancels the running trial
        assert read(env)[1][-1]["status"] == "cancelled"
        assert status(env) == "running"

        queue, second = await until_trial(4)
        assert second.ran[0] == ran[4]  # the interrupted one again
        # A crash leaves the row "running"; startup recovery marks it.
        queue._task.cancel()
        queue._watchdog_task.cancel()
        conn = connect(Path(env["config"].data_dir) / "lbl.db")
        try:
            assert recover_running_trials(conn)
        finally:
            conn.close()

        third = SearchRunner()
        queue = new_queue(env, third)
        queue.start()
        await until(lambda: status(env) == "completed")
        await queue.stop()
        assert third.ran[0] == second.ran[-1]
        assert stub.ran[:4] + second.ran[:3] + third.ran == ran

    asyncio.run(main())
    assert read(env)[0]["strategy"]["verdict"] == verdict


def test_pause_resume_cancel_and_start_again(tmp_path, uninterrupted):
    env = make_search(tmp_path)
    ran, verdict = uninterrupted
    stub = SearchRunner()
    stub.gate, stub.hold_at = asyncio.Event(), 3

    async def main():
        queue = new_queue(env, stub)
        queue.start()
        queue.enqueue_simple(env["experiment_id"])
        await until(lambda: len(stub.calls) == 3)
        queue.pause()
        stub.gate.set()  # the current trial finishes, nothing new starts
        await asyncio.sleep(0.1)
        assert len(stub.calls) == 3 and len(read(env)[1]) == 3
        stub.gate, stub.hold_at = asyncio.Event(), 6
        queue.resume_experiment(env["experiment_id"])
        await until(lambda: len(stub.calls) == 6)

        queue.cancel_experiment(env["experiment_id"])
        await until(lambda: read(env)[1][-1]["status"] == "cancelled")
        queue.resume_experiment(env["experiment_id"])  # does not revive it
        await asyncio.sleep(0.1)
        assert status(env) == "cancelled" and len(stub.calls) == 6

        queue.enqueue_simple(env["experiment_id"])  # starting it again does
        await until(lambda: status(env) == "completed")
        await queue.stop()

    asyncio.run(main())
    assert stub.ran[:6] + stub.ran[7:] == ran and stub.ran[6] == ran[5]
    assert read(env)[0]["strategy"]["verdict"] == verdict


def test_failed_rejected_and_cancelled_trials_count_as_not_working(tmp_path):
    capabilities = full_capabilities()
    for tool in capabilities.values():
        tool["spec_draft_p_min"] = False  # every p_min try is rejected at the gate
    env = make_search(tmp_path, start=split_command(CURRENT_CMD)["settings"],
                      new_model=False, capabilities=capabilities)

    def machine(settings):
        if "spec_type" not in settings:  # fastest, but the watchdog stops it
            return speed(settings, score=1, status="failed", reason="ram_pressure_abort")
        return speed(settings)

    stub = SearchRunner(machine)
    stub.gate, stub.hold_at = asyncio.Event(), 4  # one trial cancelled by hand

    async def main():
        queue = new_queue(env, stub)
        queue.start()
        queue.enqueue_simple(env["experiment_id"])
        await until(lambda: len(stub.calls) == 4)
        queue.cancel_trial(stub.calls[-1])
        await until(lambda: status(env) == "completed")
        await queue.stop()

    asyncio.run(main())
    experiment, trials = read(env)
    rejected = [t for t in trials if t["failure_reason"] == "unsupported_config"]
    assert len(rejected) == 3 and "spec_draft_p_min" in rejected[0]["failure_excerpt"]
    assert {t["failure_reason"] for t in trials} >= {"ram_pressure_abort", "cancelled"}
    assert stub.ran.count(stub.ran[3]) == 1  # the cancelled one is not repeated
    verdict = experiment["strategy"]["verdict"]
    assert experiment["error"] is None
    assert verdict["settings"]["spec_type"] == "draft-mtp"
    assert "spec_draft_p_min" not in verdict["settings"]


@pytest.mark.parametrize("new_model, kind", [(True, "nothing_worked"),
                                             (False, "start_failed")])
def test_a_start_that_never_works_completes_without_error(tmp_path, new_model, kind):
    env = make_search(tmp_path, new_model=new_model)
    stub = SearchRunner(lambda s: speed(s, status="failed", reason="oom_load"))
    assert finish(env, stub)["kind"] == kind
    experiment = read(env)[0]
    assert (experiment["status"], experiment["error"]) == ("completed", None)
    assert len(stub.calls) == (4 if new_model else 1)


def test_busy_gpu_and_manual_rerun_do_not_change_the_search(tmp_path, uninterrupted):
    env = make_search(tmp_path)
    ran, verdict = uninterrupted
    busy = [True]

    def machine(settings):
        if len(stub.calls) == 3 and busy:
            busy.clear()
            return speed(settings, status="failed", reason="precondition_failed")
        return speed(settings)

    stub = SearchRunner(machine)

    async def main():
        queue = new_queue(env, stub)
        queue.start()
        queue.enqueue_simple(env["experiment_id"])
        await until(lambda: queue.halted)
        await asyncio.sleep(0.1)
        assert len(stub.calls) == 3 and status(env) == "running"
        queue.pause()
        queue.halted = False
        queue.rerun_trial(stub.calls[0])  # an extra row the search ignores
        queue.resume_experiment(env["experiment_id"])
        await until(lambda: status(env) == "completed")
        await queue.stop()

    asyncio.run(main())
    experiment, trials = read(env)
    assert experiment["strategy"]["verdict"] == verdict
    assert len(trials) == len(ran) + 2  # the busy row and the rerun
    assert sum(t["failure_reason"] == "precondition_failed" for t in trials) == 1


def test_a_replay_that_disagrees_pauses_with_the_error(tmp_path):
    env = make_search(tmp_path)
    stub = SearchRunner()
    stub.gate, stub.hold_at = asyncio.Event(), 1

    async def main():
        queue = new_queue(env, stub)
        queue.start()
        queue.enqueue_simple(env["experiment_id"])
        await until(lambda: len(stub.calls) == 1)
        conn = connect(stub.db_path)
        try:
            strategy = get_experiment(conn, env["experiment_id"])["strategy"]
            strategy["start"]["n_batch"] = 4096
            update_experiment(conn, env["experiment_id"], {"strategy": strategy})
        finally:
            conn.close()
        stub.gate.set()
        await until(lambda: status(env) == "paused")
        await queue.stop()

    asyncio.run(main())
    assert "does not match" in read(env)[0]["error"]
    assert len(stub.calls) == 1


def test_review_counts_the_most_trials(tmp_path):
    env = make_search(tmp_path, quick=True)
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        experiment = get_experiment(conn, env["experiment_id"])
        review = review_configs(
            conn, env["config"], build_id=experiment["build_id"],
            model_ids=experiment["model_ids"], devices=["ROCm0"], space={},
            strategy=experiment["strategy"], modules=experiment["modules"],
            repetitions=1, allow_igpu=False)
    finally:
        conn.close()
    assert review["expanded"] == 20
    # load + (8384 + 1500 new prompt tokens) / 150 + 4800 answer tokens / 25
    assert review["time_estimate_s"] == pytest.approx(20 * (45 + 9884 / 150 + 192), abs=1)


@pytest.mark.parametrize("modules", [["agent_replay"], ["concurrency"]])
def test_server_latency_depths_do_not_reject_other_modules(modules):
    rules = validate_config(
        {"n_ctx": 16384, "parallel": 2}, modules=modules,
        capabilities=full_capabilities(), device="ROCm0",
        device_by_name={d["device"]: d for d in DEVICE_TABLE})
    assert rules == []


def test_search_through_the_local_runner(tmp_path, monkeypatch):
    """A current setup that leaves 200 MiB VRAM: real telemetry, real module."""
    monkeypatch.setattr(lifecycle, "HEALTH_POLL_INTERVAL_S", 0.05)
    monkeypatch.setattr(lifecycle, "BASELINE_SETTLE_S", 0.0)
    # Samples must be on disk when the runner checks constraints, as in a long run.
    monkeypatch.setattr(local, "SAMPLE_FLUSH_INTERVAL_S", 0.01)
    env = make_search(tmp_path, new_model=False, quick=True,
                      start={"n_ctx": 16384, "n_batch": 1024, "n_ubatch": 1024})
    env["server_script"].write_text('{"timings": {"prompt_n": 100, "prompt_ms": 100.0, '
                                    '"predicted_n": 100, "predicted_ms": 1000.0}}')
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:  # no MTP for this run: two starting runs and three final ones
        strategy = get_experiment(conn, env["experiment_id"])["strategy"]
        strategy["model"]["has_mtp"] = False
        update_experiment(conn, env["experiment_id"], {"strategy": strategy})
    finally:
        conn.close()
    runner = make_runner(env["config"], gpu_script={"vram_used_mb": VRAM_MB - 200})

    async def main():
        queue = QueueService(env["config"], Path(env["config"].data_dir) / "lbl.db",
                             runner, events=EventBus())
        queue.start()
        queue.enqueue_simple(env["experiment_id"])
        await until(lambda: status(env) in ("completed", "paused"), timeout=60)
        await queue.stop()

    asyncio.run(main())
    experiment, trials = read(env)
    assert [t["status"] for t in trials] == ["completed"] * 5, trials[0]["failure_excerpt"]
    verdict = experiment["strategy"]["verdict"]
    assert verdict["kind"] == "keep"
    assert verdict["score"] == pytest.approx(3548 / 1000 + 1858 / 100)


def test_api_start_goes_to_the_search(tmp_path):
    env = make_search(tmp_path, quick=True)
    client = TestClient(create_app(env["config"]))
    response = client.post(f"/api/experiments/{env['experiment_id']}/start")
    assert (response.json()["mode"], response.json()["budget"]) == ("simple", 20)
    assert status(env) == "running"
