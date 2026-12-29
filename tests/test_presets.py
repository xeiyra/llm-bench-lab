"""Preset tests (plan-m4 A7): both starter presets load as data and create
valid experiments. Baseline = one plain fixed config; placement sweep =
n_cpu_moe x moe_cache_mib."""

from __future__ import annotations

from lbl.optimizer import expand_space
from lbl.services.presets import get_preset, list_presets


def test_both_presets_load_as_data():
    presets = list_presets()
    names = [p["name"] for p in presets]
    assert "baseline" in names
    assert "placement-sweep" in names
    for preset in presets:
        assert preset["source"].endswith(".json")
        assert isinstance(preset["space"], dict)
        assert preset["strategy"]["type"] == "grid"
        assert get_preset(preset["name"])["name"] == preset["name"]
    assert get_preset("no-such-preset") is None


def test_baseline_preset_is_one_config_any_computer_can_try():
    baseline = get_preset("baseline")
    space = baseline["space"]
    assert space["n_gpu_layers"] == {"type": "fixed", "value": "all"}
    assert space["n_ctx"] == {"type": "fixed", "value": 40960}
    assert space["type_k"] == {"type": "fixed", "value": "q8_0"}
    assert space["type_v"] == {"type": "fixed", "value": "q8_0"}
    assert space["flash_attn"] == {"type": "fixed", "value": "on"}
    # Runner-owned metrics are excluded (runner injects --metrics itself).
    assert "metrics" not in space
    # Nothing that depends on one model, processor or llama.cpp fork.
    assert not {"n_cpu_moe", "moe_cache_mib", "threads", "load_mode"} & set(space)
    # Expands to exactly one config.
    assert len(expand_space(space)) == 1


def test_placement_sweep_expands_to_30_configs():
    sweep = get_preset("placement-sweep")
    configs = expand_space(sweep["space"])
    assert len(configs) == 30  # 6 n_cpu_moe x 5 moe_cache_mib
    assert sorted({c["n_cpu_moe"] for c in configs}) == [0, 8, 16, 24, 32, 40]
    assert sorted({c["moe_cache_mib"] for c in configs}) == [0, 1024, 2048, 3072, 4096]
    assert configs[0]["n_ctx"] == 40960
    assert configs[0]["type_k"] == "q8_0"
    assert configs[0]["type_v"] == "q8_0"