"""llama-swap config reading tests (plan-simple-mode phase 2, D3).

The config is invented (no real llama-swap config is read): nested macros, a
model-level macro override, and the built-in ``${PORT}`` that must stay
verbatim. Paths use the plan's ``/path/to/models`` example form (D5).
"""

from __future__ import annotations

from pathlib import Path

from lbl.services.llamaswap import (
    expand_cmd,
    load_config,
    model_path,
    render_entry,
    split_command,
    unknown_args,
)

CONFIG_TEXT = """
macros:
  "server-bin": "llama-server"
  "ctx-size": "16384"
  "base-args": "--port ${PORT} --ctx-size ${ctx-size} --cache-type-k q8_0"
models:
  "chat-model":
    macros:
      "ctx-size": "32768"
    cmd: "${server-bin} -m /path/to/models/chat.gguf ${base-args} --n-gpu-layers all --jinja"
"""

EXPANDED = (
    "llama-server -m /path/to/models/chat.gguf --port ${PORT} "
    "--ctx-size 32768 --cache-type-k q8_0 --n-gpu-layers all --jinja"
)


def config_path(tmp_path: Path) -> Path:
    path = tmp_path / "llamaswap.yaml"
    path.write_text(CONFIG_TEXT, encoding="utf-8")
    return path


def test_nested_macros_expand_to_the_expected_command(tmp_path):
    config = load_config(config_path(tmp_path))
    entry = config["models"]["chat-model"]
    # ${base-args} references ${ctx-size} (nested); the model-level macro
    # overrides the global one; ${PORT} is a llama-swap built-in and stays.
    assert expand_cmd(entry, config) == EXPANDED


def test_render_without_changes_gives_an_equal_command(tmp_path):
    config = load_config(config_path(tmp_path))
    parsed = split_command(expand_cmd(config["models"]["chat-model"], config))
    assert render_entry(parsed, {}) == EXPANDED


def test_changing_one_setting_changes_only_that_one(tmp_path):
    config = load_config(config_path(tmp_path))
    parsed = split_command(expand_cmd(config["models"]["chat-model"], config))
    rendered = render_entry(parsed, {"n_ctx": 65536})
    assert rendered == EXPANDED.replace("--ctx-size 32768", "--ctx-size 65536")
    after = split_command(rendered)
    assert after["settings"]["n_ctx"] == "65536"
    for key, value in parsed["settings"].items():
        if key != "n_ctx":
            assert after["settings"][key] == value
    assert after["other"] == parsed["other"]


def test_changing_a_setting_the_command_does_not_carry_appends_it(tmp_path):
    config = load_config(config_path(tmp_path))
    parsed = split_command(expand_cmd(config["models"]["chat-model"], config))
    rendered = render_entry(parsed, {"moe_cache_mib": 2048})
    assert rendered.endswith("--moe-cache-mib 2048")
    after = split_command(rendered)
    assert after["settings"]["moe_cache_mib"] == "2048"
    assert after["other"] == parsed["other"]


def test_quoted_arguments_survive_rendering(linux_commands):
    command = """llama-server --port ${PORT} --ctx-size 4096 --alias 'my model' --kwargs '{"a": "b c"}'"""
    rendered = render_entry(split_command(command), {"n_ctx": 8192})
    assert rendered == command.replace("4096", "8192")


def test_comment_lines_and_continuations_are_removed():
    entry = {"cmd": "llama-server \\\n  -m /path/to/models/chat.gguf\n# -c 999\n  -c 4096\n"}
    parsed = split_command(expand_cmd(entry, {}))
    assert parsed["tokens"] == ["llama-server", "-m", "/path/to/models/chat.gguf", "-c", "4096"]


def test_removing_settings_drops_every_spelling_and_form():
    parsed = split_command(
        "llama-server --spec-type draft-mtp --draft-p-min 0.2 -c 4096 "
        "--spec-draft-p-min=0.5 --spec-draft-n-max 4 -md /path/to/draft.gguf "
        "--model-draft /path/to/draft.gguf --spec-draft-model /path/to/draft.gguf --jinja")
    assert parsed["settings"]["spec_draft_model"] == "/path/to/draft.gguf"
    rendered = render_entry(parsed, {}, remove=["spec_type", "spec_draft_p_min",
                                               "spec_draft_n_max", "spec_draft_model"])
    assert rendered == "llama-server -c 4096 --jinja"


def test_optional_flag_without_a_value_does_not_swallow_the_next_one():
    parsed = split_command("llama-server -fa -ctk q8_0 --fit")
    assert parsed["settings"] == {"flash_attn": "on", "type_k": "q8_0", "fit": "on"}


def test_unknown_args_leave_out_what_a_measurement_must_not_copy():
    parsed = split_command(
        "llama-server --model=/path/to/models/chat.gguf --port ${PORT} --host 0.0.0.0 "
        "--metrics --api-key secret --api-prefix=/x --alias ${MODEL_ID} --temp -1 "
        "--slot-save-path /tmp/slots-${PORT} --no-mmap -c 4096")
    assert model_path(parsed) == "/path/to/models/chat.gguf"
    assert unknown_args(parsed) == ["--temp", "-1", "--no-mmap"]
