"""M3 measurement-module tests (plan-m3 A2-A8): server latency + concurrency
against the extended fake servers. All offline: scripted timings, /tokenize
counts, prefix-cache behaviour, error injection, request-body capture. No real
model, no GPU compute, nothing touches llama-swap or the resident server."""

import json
from pathlib import Path

from lbl.benchmarks.concurrency import percentile
from lbl.benchmarks.server_latency import (
    SAMPLING_SEED,
    WARMUP_PROMPT,
    _derive_timings,
)
from lbl.db import connect
from lbl.db.repo import list_measurements, list_resource_samples
from m2_support import make_runner, read_requests, run_trial_sync, seed_env, trial_log_path

SERVER_LATENCY = "server_latency"
CONCURRENCY = "concurrency"

# Scripted timings used across the tests: pp = 512*1000/200 = 2560 t/s,
# tg = 64*1000/1600 = 40 t/s, total = 1800 ms.
SCRIPTED_TIMINGS = {"prompt_n": 512, "prompt_ms": 200.0, "predicted_n": 64,
                    "predicted_ms": 1600.0, "cache_n": 0}
EXPECTED_PP = 512 * 1000.0 / 200.0
EXPECTED_TG = 64 * 1000.0 / 1600.0
EXPECTED_TOTAL = 1800.0


def _run(env, **runner_kwargs):
    runner = make_runner(env["config"], **runner_kwargs)
    return run_trial_sync(runner, env["trial_id"])


def _measurements(env) -> list[dict]:
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        return list_measurements(conn, env["trial_id"])
    finally:
        conn.close()


def _by_metric(rows: list[dict], metric: str) -> list[dict]:
    return [row for row in rows if row["metric"] == metric]


def _completions(env) -> list[dict]:
    """Captured /completion request bodies, warm-up probe excluded."""
    return [entry["body"] for entry in read_requests(env)
            if entry["path"] == "/completion" and entry["body"].get("prompt") != WARMUP_PROMPT]


# ------------------------------------------------------------- unit-level

def test_percentile_nearest_rank_is_exact():
    # nearest-rank (ceil), exact vs sample list.
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.95) == 4.0
    assert percentile([5.0], 0.5) == 5.0
    assert percentile([5.0], 0.95) == 5.0


def test_zero_duration_yields_no_rate_sample():
    # A zero/absent duration must not fabricate a rate (docs tolerances).
    pp, tg, total = _derive_timings({"prompt_n": 8, "prompt_ms": 0,
                                     "predicted_n": 4, "predicted_ms": 0})
    assert pp is None
    assert tg is None
    assert total == 0.0


# ------------------------------------------------------------- A2 latency

def test_server_latency_scripted_timings_persist(tmp_path):
    env = seed_env(tmp_path, modules=[SERVER_LATENCY],
                   server_script={"timings": SCRIPTED_TIMINGS,
                                 "first_chunk_delay_s": 0.05,
                                 "prefix_cache": {"enabled": False}},
                   trial_config={"repetitions": 3, "prefix_cache": False,
                                 "server_depths": [512]})
    result, _ = _run(env)
    assert result.status == "completed", result.failure_excerpt
    rows = _measurements(env)

    pp = _by_metric(rows, "pp_tps")[0]
    assert pp["module"] == SERVER_LATENCY
    assert pp["unit"] == "tok/s"
    assert pp["context_depth"] == 512  # verified /tokenize count
    assert pp["samples_source"] == "raw"
    assert pp["n"] == 3  # raw per-repetition samples stored
    assert all(abs(sample - EXPECTED_PP) <= 0.01 for sample in pp["samples"])
    assert abs(pp["median"] - EXPECTED_PP) <= 0.01  # median reported (SPEC 7.3)

    tg = _by_metric(rows, "tg_tps")[0]
    assert all(abs(sample - EXPECTED_TG) <= 0.01 for sample in tg["samples"])

    total = _by_metric(rows, "total_latency_ms")[0]
    assert total["unit"] == "ms"
    assert all(sample == EXPECTED_TOTAL for sample in total["samples"])  # exact, 0 ms

    # wall-clock TTFT within 50 ms of the scripted first-chunk delay (50 ms)
    ttft = _by_metric(rows, "ttft_ms")[0]
    assert all(abs(sample - 50.0) <= 50.0 for sample in ttft["samples"])


# ------------------------------------------------------- A3 tokenize verify

def test_tokenize_mismatch_triggers_rebuild_loop(tmp_path):
    # A deliberate +3 bias makes every first attempt mismatch; the module
    # adjusts the word count and re-verifies. The VERIFIED count (not the word
    # count, 509) is the recorded context_depth.
    env = seed_env(tmp_path, modules=[SERVER_LATENCY],
                   server_script={"tokenize_bias": 3,
                                 "prefix_cache": {"enabled": False}},
                   trial_config={"repetitions": 1, "prefix_cache": False,
                                 "server_depths": [512]})
    result, _ = _run(env)
    assert result.status == "completed", result.failure_excerpt
    tokenize_calls = [entry for entry in read_requests(env) if entry["path"] == "/tokenize"]
    assert len(tokenize_calls) >= 2  # first mismatch, then the verified rebuild
    row = _by_metric(_measurements(env), "pp_tps")[0]
    assert row["context_depth"] == 512


def test_tokenize_exact_count_is_verified_depth(tmp_path):
    # With an exact fake tokenizer the verified count equals the target on the
    # first attempt (A3: counts match the fake server's reported counts).
    env = seed_env(tmp_path, modules=[SERVER_LATENCY],
                   server_script={"prefix_cache": {"enabled": False}},
                   trial_config={"repetitions": 1, "prefix_cache": False,
                                 "server_depths": [256]})
    result, _ = _run(env)
    assert result.status == "completed", result.failure_excerpt
    tokenize_calls = [entry for entry in read_requests(env) if entry["path"] == "/tokenize"]
    assert len(tokenize_calls) == 1
    row = _by_metric(_measurements(env), "pp_tps")[0]
    assert row["context_depth"] == 256


# ----------------------------------------------------------- A4 prefix cache

def test_cold_prompts_across_depths_do_not_share_prefix(tmp_path):
    # Live-found defect: the same filler RNG sequence across depths made the
    # real server prompt cache serve the shared prefix (a 2048-token prompt
    # evaluated only 1540 tokens). Cold prompts must be distinct per depth.
    env = seed_env(tmp_path, modules=[SERVER_LATENCY],
                   server_script={"prefix_cache": {"enabled": False}},
                   trial_config={"repetitions": 2, "prefix_cache": False,
                                 "server_depths": [64, 128]})
    result, _ = _run(env)
    assert result.status == "completed", result.failure_excerpt
    prompts = [body["prompt"] for body in _completions(env)]
    assert len(prompts) == 4
    heads = {tuple(prompt.split()[:5]) for prompt in prompts}
    assert len(heads) == 4  # no two cold prompts share a filler prefix


def test_prefix_cache_on_by_default_tags_second_request(tmp_path):
    # A4: on by default; the second identical prompt's TTFT and pp_tps are
    # stored as separate tagged rows, and the cache effect is visible (reduced
    # prompt_ms -> higher pp_tps than the cold row).
    env = seed_env(tmp_path, modules=[SERVER_LATENCY],
                   server_script={"timings": SCRIPTED_TIMINGS,
                                 "prefix_cache": {"enabled": True, "cache_n": 512,
                                                 "repeat_prompt_ms": 2.0}},
                   trial_config={"repetitions": 1, "server_depths": [512]})
    result, _ = _run(env)
    assert result.status == "completed", result.failure_excerpt
    rows = _measurements(env)
    cache_rows = [row for row in rows if row["tags"].get("prefix_cache")]
    assert {row["metric"] for row in cache_rows} == {"ttft_ms", "pp_tps"}
    probe_pp = _by_metric(cache_rows, "pp_tps")[0]
    assert abs(probe_pp["samples"][0] - 512 * 1000.0 / 2.0) <= 0.01
    cold_pp = _by_metric(rows, "pp_tps")
    cold_pp = [row for row in cold_pp if not row["tags"].get("prefix_cache")][0]
    assert probe_pp["samples"][0] > cold_pp["samples"][0]  # cache effect observed
    bodies = _completions(env)
    assert len(bodies) == 2  # cold + identical probe at this depth
    assert bodies[0]["prompt"] == bodies[1]["prompt"]


def test_prefix_cache_toggled_off_sends_one_request_per_depth(tmp_path):
    env = seed_env(tmp_path, modules=[SERVER_LATENCY],
                   server_script={"timings": SCRIPTED_TIMINGS,
                                 "prefix_cache": {"enabled": True}},
                   trial_config={"repetitions": 1, "prefix_cache": False,
                                 "server_depths": [512]})
    result, _ = _run(env)
    assert result.status == "completed", result.failure_excerpt
    assert len(_completions(env)) == 1
    rows = _measurements(env)
    assert not [row for row in rows if row["tags"].get("prefix_cache")]


# ----------------------------------------------------------------- A5 bench

def test_server_module_skips_bench_and_measures_default_depths(tmp_path):
    # A5: a trial with the server_latency module spawns ZERO llama-bench
    # invocations; pp_tps/tg_tps exist for depths [512, 2048, 8192, 32768].
    env = seed_env(tmp_path, modules=[SERVER_LATENCY],
                   server_script={"timings": SCRIPTED_TIMINGS,
                                 "prefix_cache": {"enabled": False}},
                   trial_config={"repetitions": 1, "prefix_cache": False})
    result, _ = _run(env)
    assert result.status == "completed", result.failure_excerpt
    invocations = [json.loads(line)
                   for line in env["invocation_log"].read_text().splitlines()]
    assert len(invocations) == 1  # the server launch only; no bench argv
    assert "--port" in invocations[0] and "-o" not in invocations[0]
    rows = _measurements(env)
    assert {row["context_depth"] for row in _by_metric(rows, "pp_tps")} == {512, 2048, 8192, 32768}
    assert {row["context_depth"] for row in _by_metric(rows, "tg_tps")} == {512, 2048, 8192, 32768}


def test_depths_clamped_to_n_ctx_minus_generation_reserve(tmp_path):
    # A5 second scenario: n_ctx=3000 with the 128-token generation reserve
    # clamps 8192 and 32768 down to 2872.
    env = seed_env(tmp_path, modules=[SERVER_LATENCY],
                   server_script={"timings": SCRIPTED_TIMINGS,
                                 "prefix_cache": {"enabled": False}},
                   trial_config={"repetitions": 1, "prefix_cache": False, "n_ctx": 3000})
    result, _ = _run(env)
    assert result.status == "completed", result.failure_excerpt
    rows = _measurements(env)
    assert {row["context_depth"] for row in _by_metric(rows, "pp_tps")} == {512, 2048, 2872}


# ------------------------------------------------------------ A6 concurrency

def test_concurrency_default_level_runs_and_stores_metrics(tmp_path):
    # A6: default level [1] runs and stores agg_tps, req_tps_p50/p95,
    # ttft_p50_ms/p95_ms and the error count.
    env = seed_env(tmp_path, modules=[CONCURRENCY],
                   server_script={"timings": SCRIPTED_TIMINGS,
                                 "first_chunk_delay_s": 0.02})
    result, _ = _run(env)
    assert result.status == "completed", result.failure_excerpt
    rows = _measurements(env)
    assert {row["metric"] for row in rows} == {"agg_tps", "req_tps_p50", "req_tps_p95",
                                               "ttft_p50_ms", "ttft_p95_ms"}
    for row in rows:
        assert row["module"] == CONCURRENCY
        assert row["concurrency"] == 1
        assert row["samples_source"] == "aggregate"
        assert row["tags"]["errors"] == 0
    p50 = _by_metric(rows, "req_tps_p50")[0]
    assert abs(p50["samples"][0] - EXPECTED_TG) <= 0.01  # exact vs scripted list
    ttft_p95 = _by_metric(rows, "ttft_p95_ms")[0]
    assert ttft_p95["unit"] == "ms"
    assert ttft_p95["samples"][0] >= 20.0  # scripted first-chunk delay


def test_concurrency_level_above_parallel_slots_skipped_with_reason(tmp_path):
    # A6: level 2 with parallel_slots=1 is skipped WITH a recorded reason;
    # the trial still completes and level 1 still runs.
    env = seed_env(tmp_path, modules=[CONCURRENCY],
                   server_script={"timings": SCRIPTED_TIMINGS},
                   trial_config={"concurrency_levels": [1, 2], "parallel": 1})
    result, _ = _run(env)
    assert result.status == "completed", result.failure_excerpt
    rows = _measurements(env)
    assert {row["concurrency"] for row in rows} == {1}
    log_text = trial_log_path(env["config"], env["trial_id"]).read_text()
    assert "concurrency level 2 skipped" in log_text
    assert "parallel_slots" in log_text


def test_concurrency_level_two_with_two_slots_runs(tmp_path):
    # A6: level 2 with parallel_slots=2 runs against the fake; error injection
    # is counted; percentiles are exact against the surviving sample list.
    env = seed_env(tmp_path, modules=[CONCURRENCY],
                   server_script={"timings_list": [SCRIPTED_TIMINGS,
                                                  {**SCRIPTED_TIMINGS, "predicted_ms": 3200.0}],
                                 "first_chunk_delay_s": 0.02,
                                 "errors": {"every_n": 2}},
                   trial_config={"concurrency_levels": [2], "parallel": 2})
    result, _ = _run(env)
    assert result.status == "completed", result.failure_excerpt
    rows = _measurements(env)
    assert rows and all(row["concurrency"] == 2 for row in rows)
    assert all(row["tags"]["errors"] == 1 for row in rows)  # request 2 injected-error
    assert len(_completions(env)) == 2  # both level members hit the server
    # request 1 carries timings_list[0] (40 t/s); request 2 errored out, so the
    # surviving per-request sample list is the single first value.
    p50 = _by_metric(rows, "req_tps_p50")[0]
    assert abs(p50["samples"][0] - EXPECTED_TG) <= 0.01


# ---------------------------------------------------------- A7 pinned shape

def test_pinned_sampling_request_shape(tmp_path):
    # A7: captured bodies show /completion (not /chat/completions),
    # temperature 0, fixed seed, ignore_eos true, n_predict = target generation
    # length, stream true on TTFT requests.
    env = seed_env(tmp_path, modules=[SERVER_LATENCY],
                   server_script={"timings": SCRIPTED_TIMINGS,
                                 "prefix_cache": {"enabled": False}},
                   trial_config={"repetitions": 1, "prefix_cache": False,
                                 "server_depths": [512], "n_gen": 96})
    result, _ = _run(env)
    assert result.status == "completed", result.failure_excerpt
    bodies = _completions(env)
    assert bodies
    for body in bodies:
        assert body["temperature"] == 0
        assert body["seed"] == SAMPLING_SEED
        assert body["ignore_eos"] is True
        assert body["n_predict"] == 96
        assert body["stream"] is True
    paths = {entry["path"] for entry in read_requests(env)}
    assert "/chat/completions" not in paths


# ------------------------------------------------------- A8 telemetry phases

def test_telemetry_phases_tagged_per_module_stage(tmp_path):
    # A8: telemetry phases tagged per module stage. Config order is deliberately
    # reversed to prove the runner enforces server latency -> concurrency.
    env = seed_env(tmp_path, modules=[CONCURRENCY, SERVER_LATENCY],
                   server_script={"timings": SCRIPTED_TIMINGS,
                                 "first_chunk_delay_s": 0.2,
                                 "prefix_cache": {"enabled": False}},
                   trial_config={"repetitions": 1, "prefix_cache": False,
                                 "server_depths": [512]})
    result, events = _run(env)
    assert result.status == "completed", result.failure_excerpt
    module_stages = [data["module"] for event_type, data in events
                     if event_type == "trial.progress" and data.get("module")]
    assert module_stages[:2] == [SERVER_LATENCY, CONCURRENCY]
    conn = connect(Path(env["config"].data_dir) / "lbl.db")
    try:
        samples = list_resource_samples(conn, env["trial_id"])
    finally:
        conn.close()
    phases = {sample["phase"] for sample in samples}
    assert SERVER_LATENCY in phases
    assert CONCURRENCY in phases
