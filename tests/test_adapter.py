"""Adapter unit tests (plan-m2 deliverable 2): canonical config -> command
lines, gating, hashing and bench JSONL parsing — all pure functions, no
subprocesses (SPEC §5.2 spellings verified against the b13385 fixtures)."""

import json
from pathlib import Path

import pytest

from lbl import llamacpp

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "builds"


def load_capabilities(build: str) -> dict:
    return json.loads((FIXTURES / build / "capabilities.json").read_text())


BUILD = {"bench_path": "/fake/bin/llama-bench", "server_path": "/fake/bin/llama-server"}


# ------------------------------------------------------------ command building

def test_bench_command_defaults():
    argv, dropped = llamacpp.build_bench_command(
        {"n_gpu_layers": 16}, BUILD, model_path="/m/model.gguf")
    assert argv[0] == "/fake/bin/llama-bench"
    assert argv[1:11] == ["-o", "jsonl", "-d", "0,4096,16384,32768",
                          "-p", "512", "-n", "128", "-r", "3"]
    assert "-m" in argv and "/m/model.gguf" in argv
    assert "-ngl" in argv and "16" in argv
    assert dropped == []


def test_bench_param_overrides():
    argv, _ = llamacpp.build_bench_command(
        {}, BUILD, depths=[0, 4096], n_prompt=256, n_gen=64, repetitions=2)
    text = " ".join(argv)
    assert "-d 0,4096" in text and "-p 256" in text and "-n 64" in text and "-r 2" in text


def test_bench_never_receives_n_ctx_or_fit():
    argv, dropped = llamacpp.build_bench_command(
        {"n_ctx": 4096, "fit": "on"}, BUILD)
    assert "n_ctx" in dropped and "fit" in dropped
    assert "-c" not in argv and "--ctx-size" not in argv and "-fit" not in argv


def test_server_command_carries_runner_owned_flags():
    argv, dropped = llamacpp.build_server_command(
        {"n_ctx": 4096}, BUILD, model_path="/m/model.gguf", port=1234)
    assert argv[1:3] == ["-m", "/m/model.gguf"]
    assert "-c" in argv and "4096" in argv  # server accepts n_ctx
    assert argv[-5:] == ["--host", "127.0.0.1", "--port", "1234", "--metrics"]
    assert "--metrics" in argv
    # --props stays off and --slots is left at its default: never passed.
    assert "--props" not in argv and "--slots" not in argv
    assert dropped == []


def test_flagpair_negations_use_tool_spellings():
    argv, _ = llamacpp.build_server_command(
        {"jinja": False, "cache_prompt": False, "cont_batching": False, "repack": False},
        BUILD)
    text = " ".join(argv)
    assert "--no-jinja" in text and "--no-cache-prompt" in text
    assert "--no-cont-batching" in text and "--no-repack" in text
    argv, _ = llamacpp.build_server_command({"jinja": True, "repack": True}, BUILD)
    text = " ".join(argv)
    assert "--jinja" in text and "--repack" in text
    assert "--no-jinja" not in text and "--no-repack" not in text


def test_nkvo_passes_verified_flag_per_tool():
    # Live-found: nkvo changed the placement estimate but no flag reached the
    # server. Help fixtures: server -nkvo/-kvo pair, bench -nkvo <0|1>.
    srv_on, dropped = llamacpp.build_server_command({"nkvo": True}, BUILD)
    assert "-nkvo" in srv_on and dropped == []
    srv_off, _ = llamacpp.build_server_command({"nkvo": False}, BUILD)
    assert "-kvo" in srv_off and "-nkvo" not in srv_off
    bench_on, _ = llamacpp.build_bench_command({"nkvo": True}, BUILD)
    assert bench_on[bench_on.index("-nkvo") + 1] == "1"
    bench_off, _ = llamacpp.build_bench_command({"nkvo": False}, BUILD)
    assert bench_off[bench_off.index("-nkvo") + 1] == "0"


def test_repack_value_style_differs_per_tool():
    bench_argv, _ = llamacpp.build_bench_command({"repack": True}, BUILD)
    bench_off, _ = llamacpp.build_bench_command({"repack": False}, BUILD)
    assert bench_argv[-2:] == ["--repack", "1"]
    assert bench_off[-2:] == ["--repack", "0"]


def _arch_build() -> dict:
    meta = json.loads((FIXTURES / "build-rocm" / "meta.json").read_text())
    return {"bench_path": meta["tools"]["llama-bench"],
            "server_path": meta["tools"]["llama-server"]}


@pytest.mark.parametrize("value", ["all", "auto"])
def test_bench_n_gpu_layers_aliases_map_to_minus_one(value):
    # Appendix C defect 1: bench's -ngl is integer-only (default -1 = all layers).
    build = _arch_build()
    caps = load_capabilities("build-rocm")
    assert llamacpp.unsupported_config_keys({"n_gpu_layers": value}, caps) == []
    argv, dropped = llamacpp.build_bench_command(
        {"n_gpu_layers": value}, build, model_path="/m/model.gguf")
    assert argv[argv.index("-ngl") + 1] == "-1"
    assert dropped == []


@pytest.mark.parametrize("value", ["all", "auto"])
def test_server_n_gpu_layers_aliases_stay_verbatim(value):
    # Server help accepts auto|all|N; only bench needs the integer form.
    build = _arch_build()
    argv, dropped = llamacpp.build_server_command(
        {"n_gpu_layers": value}, build, model_path="/m/model.gguf")
    assert argv[argv.index("-ngl") + 1] == value
    assert dropped == []


def test_bench_n_gpu_layers_alias_normalized_in_batch_list():
    argv, _ = llamacpp.build_bench_command(
        {"n_gpu_layers": ["all", 16]}, _arch_build(), model_path="/m/model.gguf")
    assert argv[argv.index("-ngl") + 1] == "-1,16"
    # bench echoes -1 in its JSONL rows; attribution still matches config "all".
    assert llamacpp.row_matches_config({"n_gpu_layers": -1}, {"n_gpu_layers": "all"})


def test_server_n_gpu_layers_verbatim_in_batch_list():
    argv, _ = llamacpp.build_server_command(
        {"n_gpu_layers": ["all", "auto"]}, _arch_build(), model_path="/m/model.gguf")
    assert argv[argv.index("-ngl") + 1] == "all,auto"


def test_extra_args_appended_and_collision_rejected():
    argv, _ = llamacpp.build_command("llama-server", {"extra_args": ["--my-flag", "x"]},
                                     binary="/b/llama-server")
    assert argv[-2:] == ["--my-flag", "x"]
    with pytest.raises(llamacpp.ExtraArgsCollision):
        llamacpp.build_command("llama-server", {"extra_args": ["--jinja"]},
                               binary="/b/llama-server")


def test_dropped_for_tool():
    dropped = llamacpp.dropped_for_tool("llama-bench", {"n_ctx": 4096, "fit": "on",
                                                        "n_gpu_layers": 16})
    assert dropped == ["fit", "n_ctx"]
    assert llamacpp.dropped_for_tool("llama-server", {"n_ctx": 4096}) == []


# ------------------------------------------------------------------- gating (A6 unit)

def test_b11223_lacks_moe_cache_mib_everywhere():
    caps = load_capabilities("b11223")
    unsupported = llamacpp.unsupported_config_keys({"moe_cache_mib": 512}, caps)
    assert unsupported == ["moe_cache_mib"]
    assert llamacpp.unsupported_config_keys({"n_gpu_layers": 16}, caps) == []


def test_b13385_has_moe_cache_mib_on_server_only():
    caps = load_capabilities("b13385")
    # Passes build-level gating (present on llama-server); bench drops it per tool.
    assert llamacpp.unsupported_config_keys({"moe_cache_mib": 512}, caps) == []
    assert llamacpp.dropped_for_tool("llama-bench", {"moe_cache_mib": 512}) == ["moe_cache_mib"]
    assert llamacpp.dropped_for_tool("llama-server", {"moe_cache_mib": 512}) == []


def test_gating_ignores_runner_owned_and_non_flag_keys():
    caps = load_capabilities("b11223")
    assert llamacpp.unsupported_config_keys(
        {"modules": ["throughput"], "depths": [0], "metrics": True}, caps) == []


# ---------------------------------------------------------------------- hashing

def test_config_hash_is_canonical():
    args = dict(model_id=1, model_sha256="sha256:abc", build_id=2,
                config={"n_gpu_layers": 16, "device": "ROCm0"}, modules=["throughput"])
    h1 = llamacpp.config_hash(**args)
    h2 = llamacpp.config_hash(**{**args, "config": {"device": "ROCm0", "n_gpu_layers": 16},
                                 "modules": ["throughput"]})
    assert h1 == h2 and h1.startswith("sha256:")
    h3 = llamacpp.config_hash(**{**args, "config": {"n_gpu_layers": 32}})
    assert h3 != h1
    # modules are sorted inside the hash, so order must not matter:
    assert llamacpp.config_hash(**{**args, "modules": ["a", "b"]}) == \
        llamacpp.config_hash(**{**args, "modules": ["b", "a"]})


def test_shell_command_quotes():
    assert llamacpp.shell_command(["/b/bin", "-m", "/path with space/m.gguf"]) == \
        "/b/bin -m '/path with space/m.gguf'"


# ----------------------------------------------------------------- bench JSONL

def test_parse_bench_row_tolerates_garbage():
    assert llamacpp.parse_bench_row("") is None
    assert llamacpp.parse_bench_row("not json") is None
    assert llamacpp.parse_bench_row("[1,2]") is None
    row = llamacpp.parse_bench_row('{"n_prompt": 512, "n_gen": 0, "avg_ts": 100.0}')
    assert row == {"n_prompt": 512, "n_gen": 0, "avg_ts": 100.0}


def test_row_matches_config_by_fields_not_order():
    row = {"n_gpu_layers": 16, "n_threads": 8, "n_prompt": 512, "n_gen": 0}
    assert llamacpp.row_matches_config(row, {"n_gpu_layers": 16})
    assert not llamacpp.row_matches_config(row, {"n_gpu_layers": 32})
    assert llamacpp.row_matches_config(row, {})  # nothing in common: tolerated
    assert llamacpp.row_matches_config({"n_gpu_layers": 16}, {"n_gpu_layers": "16"})


def test_rows_to_measurements_pp_tg_split():
    rows = [
        {"n_prompt": 512, "n_gen": 0, "n_depth": 0, "avg_ts": 100.0,
         "samples_ts": [100.0, 100.2, 99.8]},
        {"n_prompt": 0, "n_gen": 128, "n_depth": 4096, "avg_ts": 30.0},
        {"n_prompt": 512, "n_gen": 128, "n_depth": 0},  # mixed shape: skipped
    ]
    measurements = llamacpp.rows_to_measurements(rows, tags={"trial_id": 7})
    assert len(measurements) == 2
    pp, tg = measurements
    assert pp["metric"] == "pp_tps" and pp["context_depth"] == 0 and pp["n"] == 3
    assert pp["mean"] == pytest.approx(100.0) and pp["samples_source"] == "raw"
    assert pp["tags"] == {"trial_id": 7}
    # tg row has no samples_ts: falls back to avg_ts (drift-tolerant)
    assert tg["metric"] == "tg_tps" and tg["n"] == 1 and tg["samples"] == [30.0]
    assert tg["stddev"] == 0.0


def test_env_snapshot_allowlist_and_exec_env(linux_commands):
    environ = {"PATH": "/usr/bin", "HSA_ENABLE_SDMA": "0", "GGML_BACKEND": "ROCm",
               "SECRET_TOKEN": "no", "HOME": "/root"}
    snapshot = llamacpp.capture_env(environ, lib_dir="/fake/lib")
    assert snapshot["LD_LIBRARY_PATH"] == "/fake/lib"
    assert snapshot["HSA_ENABLE_SDMA"] == "0"
    assert snapshot["GGML_BACKEND"] == "ROCm"
    assert "PATH" not in snapshot and "SECRET_TOKEN" not in snapshot
    env = llamacpp.exec_env(environ, lib_dir="/fake/lib")
    assert env["PATH"] == "/usr/bin"  # exec needs PATH; the snapshot never records it
    assert env["GGML_BACKEND"] == "ROCm"
    assert "SECRET_TOKEN" not in env