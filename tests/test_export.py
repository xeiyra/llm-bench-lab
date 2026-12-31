"""Export tests (plan-m4 A6): shell command shell-quoted (paths with spaces),
LD_LIBRARY_PATH + model path + canonical flags from the adapter, canonical
JSON round-trips, KEY=value env block, comments carry build commit + trial id
+ measured values. Offline; the export never runs anything."""

from __future__ import annotations

import json
import shlex

import pytest

from lbl.services.export import export_trial

# The Linux form of the export; the PowerShell one is in test_hostos.py.
pytestmark = pytest.mark.usefixtures("linux_commands")

# Paths with spaces: the shell-quoted export must survive a copy-paste.
LIB_DIR = "/tmp/build dir with spaces/bin"
SERVER = "/tmp/build dir with spaces/bin/llama-server"
MODEL = "/tmp/model dir/m-00001-of-00002.gguf"

BUILD = {
    "label": "fake build",
    "git_commit": "451ada150",
    "lib_dir": LIB_DIR,
    "server_path": SERVER,
}

CONFIG = {
    "device": "ROCm0",
    "n_gpu_layers": "all",
    "n_cpu_moe": 14,
    "moe_cache_mib": 1024,
    "n_ctx": 204800,
    "type_k": "q8_0",
    "type_v": "q8_0",
    "flash_attn": "on",
    "nkvo": False,          # NON_FLAG_KEYS: never passed as a flag
    "mmproj_offload": True,  # likewise
}

TRIAL = {
    "id": 7,
    "experiment_id": 3,
    "config": CONFIG,
    "env_snapshot": {"GGML_VK_FORCE_VENDOR": "RADV", "LC_ALL": "C"},
}

MODEL_ROW = {"shard_paths": [MODEL]}

MEASUREMENTS = [
    {"metric": "tg_tps", "mean": 30.5, "n": 3, "context_depth": 4096, "unit": "t/s"},
    {"metric": "pp_tps", "mean": 900.25, "n": 3, "context_depth": None, "unit": "t/s"},
]


def test_shell_export_quotes_paths_and_carries_everything():
    payload = export_trial(TRIAL, BUILD, MODEL_ROW, MEASUREMENTS, fmt="shell")
    content = payload["content"]
    lines = content.splitlines()

    # Comments: trial id, build commit, measured values.
    assert lines[0] == "# llm-bench-lab trial export"
    assert "# trial: 7 (experiment 3)" in content
    assert "# build: fake build commit 451ada150" in content
    assert "# measured: tg_tps mean=30.5 n=3 depth=4096 unit=t/s" in content
    assert "# measured: pp_tps mean=900.25 n=3 unit=t/s" in content

    # LD_LIBRARY_PATH, shell-quoted because the path has spaces.
    assert f"export LD_LIBRARY_PATH={shlex.quote(LIB_DIR)}" in lines
    assert f"export LD_LIBRARY_PATH='{LIB_DIR}'" in lines

    # The command line: adapter-built argv, shell-quoted, model path quoted.
    command_line = lines[-1]
    argv = shlex.split(command_line)
    assert argv[0] == SERVER
    assert "-m" in argv and argv[argv.index("-m") + 1] == MODEL
    # Canonical flags from the adapter's table (same code path as the runner).
    assert "--port" in argv and "8080" in argv
    assert "--metrics" in argv
    joined = " ".join(argv)
    assert "--n-cpu-moe" in joined and "14" in joined
    assert "--moe-cache-mib" in joined and "1024" in joined
    # NON_FLAG_KEYS inputs never become flags.
    assert "nkvo" not in joined and "mmproj_offload" not in joined
    assert "--n-gpu-layers" in joined or "-ngl" in joined


def test_shell_export_resolves_main_shard_and_falls_back_to_path(tmp_path):
    # Appendix C defect 2: -m is the main shard file, never the model directory.
    model_dir = tmp_path / "model-dir"
    model_dir.mkdir()
    shard = tmp_path / "model-dir" / "m-00001-of-00002.gguf"
    shard.write_bytes(b"GGUF")
    row = {"path": str(model_dir), "shard_paths": [str(shard)]}
    payload = export_trial(TRIAL, BUILD, row, MEASUREMENTS, fmt="shell")
    argv = shlex.split(payload["content"].splitlines()[-1])
    assert argv[argv.index("-m") + 1] == str(shard)

    # Empty shard_paths: fall back to path, file or otherwise (previous behavior).
    for fallback in (str(shard), str(model_dir)):
        row = {"path": fallback, "shard_paths": []}
        payload = export_trial(TRIAL, BUILD, row, MEASUREMENTS, fmt="shell")
        argv = shlex.split(payload["content"].splitlines()[-1])
        assert argv[argv.index("-m") + 1] == fallback


def test_json_export_roundtrips_config():
    payload = export_trial(TRIAL, BUILD, MODEL_ROW, MEASUREMENTS, fmt="json")
    document = json.loads(payload["content"])
    assert document["trial_id"] == 7
    assert document["build_commit"] == "451ada150"
    # Canonical JSON round-trips to the same config, verbatim.
    assert document["config"] == CONFIG
    assert json.loads(json.dumps(document["config"], sort_keys=True)) == CONFIG


def test_env_export_key_value_with_ld_library_path_first():
    payload = export_trial(TRIAL, BUILD, MODEL_ROW, MEASUREMENTS, fmt="env")
    lines = payload["content"].splitlines()
    kv_lines = [line for line in lines if "=" in line and not line.startswith("#")]
    assert kv_lines[0].startswith("LD_LIBRARY_PATH=")
    assert kv_lines[0] == f"LD_LIBRARY_PATH={LIB_DIR}"
    assert "GGML_VK_FORCE_VENDOR=RADV" in kv_lines
    assert "LC_ALL=C" in kv_lines
    # Comments still carry the identity lines.
    assert "# trial: 7 (experiment 3)" in payload["content"]


def test_env_export_falls_back_to_build_lib_dir():
    trial = {**TRIAL, "env_snapshot": {}}
    payload = export_trial(trial, BUILD, MODEL_ROW, MEASUREMENTS, fmt="env")
    assert "LD_LIBRARY_PATH=" in payload["content"]


def test_unknown_format_raises():
    with pytest.raises(ValueError, match="unknown export format"):
        export_trial(TRIAL, BUILD, MODEL_ROW, MEASUREMENTS, fmt="ini")


def test_shell_export_without_model_row_omits_model_path():
    payload = export_trial(TRIAL, BUILD, None, MEASUREMENTS, fmt="shell")
    argv = shlex.split(payload["content"].splitlines()[-1])
    assert "-m" not in argv