"""Validity registry tests (plan-m4 A3): every rule has a pass AND a fail
case; violations carry ``{rule, failure_reason, excerpt}`` with the rule id in
the excerpt; params override defaults. Offline, no subprocesses."""

from __future__ import annotations

from lbl.validity import (
    DEFAULT_RULE_PARAMS,
    RULE_IDS,
    RULE_SET_VERSION,
    check_device,
    check_extra_shards,
    rule_params_from_strategy,
    validate_config,
)
from m2_support import DEVICE_TABLE, full_capabilities

DEVICE_BY_NAME = {d["device"]: d for d in DEVICE_TABLE}


def violations(config, *, modules=("throughput",), capabilities=None,
               device="ROCm0", allow_igpu=False, mtp_layers=None,
               placement=None, budgets=None, margin_mb=0, params=None):
    return validate_config(
        config, modules=list(modules),
        capabilities=capabilities if capabilities is not None else full_capabilities(),
        device=device, device_by_name=DEVICE_BY_NAME, allow_igpu=allow_igpu,
        mtp_layers=mtp_layers, placement=placement, budgets=budgets,
        margin_mb=margin_mb, params=params,
    )


def rule_ids(violations_list):
    return [v["rule"] for v in violations_list]


def test_registry_shape():
    assert RULE_SET_VERSION == "m5-v4"
    assert len(RULE_IDS) == len(set(RULE_IDS))
    assert set(RULE_IDS) == {
        "n_ubatch_le_n_batch", "n_ctx_explicit", "fit_exclusion",
        "n_ctx_covers_prompts", "per_slot_context", "quant_kv_needs_flash_attn",
        "device_valid", "extra_shards_readable", "placement_budget",
        "placement_floor", "vram_usage_band", "reasoning_capability",
        "spec_capability", "spec_draft_needs_spec_type",
    }


def test_every_rule_id_appears_in_its_own_excerpt(tmp_path):
    # One violating config per rule; the excerpt names the rule id.
    readable = tmp_path / "shard.gguf"
    readable.write_bytes(b"x")
    no_reasoning = {t: {k: k != "reasoning_format"
                        for k in full_capabilities()["llama-server"]}
                    for t in ("llama-server", "llama-bench", "llama-perplexity")}
    cases = [
        ("n_ubatch_le_n_batch", {"n_batch": 1024, "n_ubatch": 2048}, {}),
        ("n_ctx_explicit", {}, {"modules": ["server_latency"]}),
        ("fit_exclusion", {"fit": "on", "n_ctx": 4096}, {}),
        ("n_ctx_covers_prompts", {"n_ctx": 1024}, {"modules": ["server_latency"]}),
        ("per_slot_context", {"parallel": 4, "n_ctx": 8192}, {}),
        ("quant_kv_needs_flash_attn", {"flash_attn": "off", "type_k": "q8_0"}, {}),
        ("device_valid", {}, {"device": ""}),
        ("extra_shards_readable",
         {"extra_shards": [str(tmp_path / "missing.gguf")]}, {}),
        ("placement_budget", {},
         {"placement": {"vram_peak_mb": 99999.0, "ram_peak_mb": 1.0},
          "budgets": {"vram_budget_mb": 1000, "ram_budget_mb": 10000}}),
        ("placement_floor", {},
         {"placement": {"vram_peak_mb": 100.0, "ram_peak_mb": 1.0},
          "params": {"placement_floor": {"min_vram_mb": 1000}}}),
        ("vram_usage_band", {},
         {"placement": {"vram_peak_mb": 99999.0, "ram_peak_mb": 1.0},
          "budgets": {"vram_budget_mb": 1000, "ram_budget_mb": 10000},
          "params": {"vram_usage_band": {"max_pct": 90}}}),
        ("reasoning_capability", {"reasoning_format": "deepseek"},
         {"capabilities": no_reasoning}),
        ("spec_capability", {"spec_type": "draft-mtp"}, {}),
        ("spec_draft_needs_spec_type", {"spec_type": "none", "spec_draft_n_max": 4}, {}),
    ]
    for rule_id, config, kwargs in cases:
        found = violations(config, **kwargs)
        assert rule_id in rule_ids(found), f"{rule_id} did not fire: {rule_ids(found)}"
        violation = next(v for v in found if v["rule"] == rule_id)
        assert violation["excerpt"].startswith(f"{rule_id}:")
        assert violation["failure_reason"] in ("unsupported_config", "other")
    # Sanity: the readable shard case passes (guard against test-only artifacts).
    assert violations({"extra_shards": [str(readable)]}) == []


# ---------------------------------------------------------------- pass cases

def test_clean_config_is_valid():
    assert violations({"n_batch": 4096, "n_ubatch": 2048, "n_ctx": 204800,
                       "flash_attn": "on"}) == []


# ------------------------------------------------------- per-rule pass/fail

def test_n_ubatch_le_n_batch():
    assert violations({"n_batch": 2048, "n_ubatch": 2048}) == []
    assert violations({"n_batch": 2048, "n_ubatch": 4096})[0]["rule"] == "n_ubatch_le_n_batch"
    # Either unset -> rule skips (other rules own it).
    assert violations({"n_batch": 2048}) == []
    assert violations({"n_ubatch": 2048}) == []


def test_n_ctx_explicit_server_modules_only():
    # Throughput-only: n_ctx not required (bench sizes ctx from depths).
    assert violations({}) == []
    server = {"modules": ("server_latency",)}
    assert violations({}, **server)[0]["rule"] == "n_ctx_explicit"
    assert violations({"n_ctx": 32896}, **server) == []
    # fit=on adjusts context itself -> exempt.
    assert violations({"fit": "on"}, **server) == []


def test_fit_exclusion():
    assert violations({"fit": "on"}) == []
    assert violations({"fit": "off", "n_ctx": 4096}) == []
    for key in ("n_gpu_layers", "n_ctx", "n_cpu_moe"):
        found = violations({"fit": "on", key: 1})
        assert found[0]["rule"] == "fit_exclusion"
        assert key in found[0]["excerpt"]


def test_n_ctx_covers_prompts():
    server = {"modules": ("server_latency",)}
    # Default params: max(512, 2048, 8192, 32768) + 128 = 32896 needed.
    assert violations({"n_ctx": 32896}, **server) == []
    assert violations({"n_ctx": 32895}, **server)[0]["rule"] == "n_ctx_covers_prompts"
    # Params override: smaller server depths -> smaller requirement.
    params = {"n_ctx_covers_prompts": {"server_depths": [512, 2048], "n_gen": 128}}
    assert violations({"n_ctx": 2176}, **server, params=params) == []
    assert violations({"n_ctx": 2048}, **server, params=params)[0]["rule"] == "n_ctx_covers_prompts"
    assert DEFAULT_RULE_PARAMS["n_ctx_covers_prompts"]["n_gen"] == 128


def test_per_slot_context():
    # parallel explicit + n_ctx explicit only; per-slot >= longest depth.
    assert violations({"parallel": 1, "n_ctx": 32768}) == []
    # 32768/2 = 16384 < 32768 longest prompt -> fails.
    found = violations({"parallel": 2, "n_ctx": 32768})
    assert found[0]["rule"] == "per_slot_context"
    # parallel unset or n_ctx unset -> skip.
    assert violations({"n_ctx": 8192}) == []
    assert violations({"parallel": 2}) == []
    params = {"per_slot_context": {"server_depths": [512, 2048]}}
    assert violations({"parallel": 4, "n_ctx": 8192}, params=params) == []  # 2048 >= 2048
    assert violations({"parallel": 8, "n_ctx": 8192}, params=params)[0]["rule"] == "per_slot_context"


def test_quant_kv_needs_flash_attn():
    assert violations({"flash_attn": "on", "type_k": "q8_0"}) == []
    assert violations({"flash_attn": "off", "type_k": "f16"}) == []
    found = violations({"flash_attn": "off", "type_k": "q8_0"})
    assert found[0]["rule"] == "quant_kv_needs_flash_attn"
    assert "type_k" in found[0]["excerpt"]
    found = violations({"flash_attn": "off", "type_v": "q4_0"})
    assert found[0]["rule"] == "quant_kv_needs_flash_attn"
    assert "type_v" in found[0]["excerpt"]


def test_device_valid_and_igpu_exclusion():
    assert violations({"device": "ROCm0"}, device="ROCm0") == []
    # Empty device: no implicit auto (iGPU trap).
    assert violations({}, device="")[0]["rule"] == "device_valid"
    # Unknown device.
    found = violations({}, device="ROCm9")
    assert found[0]["rule"] == "device_valid"
    assert "not in the build's device table" in found[0]["excerpt"]
    # iGPU excluded unless allow_igpu.
    found = violations({}, device="Vulkan1")
    assert found[0]["rule"] == "device_valid"
    assert "is an iGPU (excluded from trials)" in found[0]["excerpt"]
    assert violations({}, device="Vulkan1", allow_igpu=True) == []
    # check_device is the single source of the M2-pinned strings.
    assert check_device("ROCm9", DEVICE_BY_NAME) == \
        "device 'ROCm9' not in the build's device table"
    assert check_device("Vulkan1", DEVICE_BY_NAME) == \
        "device 'Vulkan1' is an iGPU (excluded from trials)"
    assert check_device("Vulkan1", DEVICE_BY_NAME, allow_igpu=True) is None


def test_extra_shards_readable_fails_other(tmp_path):
    good = tmp_path / "extra.gguf"
    good.write_bytes(b"x")
    assert violations({"extra_shards": [str(good)]}) == []
    assert violations({"extra_shards": []}) == []
    found = violations({"extra_shards": [str(tmp_path / "gone.gguf")]})
    assert found[0]["rule"] == "extra_shards_readable"
    assert found[0]["failure_reason"] == "other"  # M2 taxonomy kept
    assert check_extra_shards({"extra_shards": [str(tmp_path / "gone.gguf")]}) == \
        f"unreadable extra_shards: {tmp_path / 'gone.gguf'}"


def test_placement_budget():
    budgets = {"vram_budget_mb": 1000, "ram_budget_mb": 10000}
    inside = {"vram_peak_mb": 900.0, "ram_peak_mb": 5000.0}
    assert violations({}, placement=inside, budgets=budgets) == []
    # Margin applies before comparison.
    assert violations({}, placement=inside, budgets=budgets, margin_mb=200)[0]["rule"] \
        == "placement_budget"
    over_vram = {"vram_peak_mb": 1200.0, "ram_peak_mb": 1.0}
    found = violations({}, placement=over_vram, budgets=budgets)
    assert found[0]["rule"] == "placement_budget"
    assert "vram_peak_mb" in found[0]["excerpt"]
    over_ram = {"vram_peak_mb": 1.0, "ram_peak_mb": 20000.0}
    found = violations({}, placement=over_ram, budgets=budgets)
    assert "ram_peak_mb" in found[0]["excerpt"]
    # Skipped when either input unavailable (documented decision).
    assert violations({}, placement=None, budgets=budgets) == []
    assert violations({}, placement=inside, budgets=None) == []


def test_placement_floor():
    placement = {"vram_peak_mb": 900.0, "ram_peak_mb": 5000.0}
    # Inert until the experiment sets a floor (no default entry).
    assert violations({}, placement=placement) == []
    params = {"placement_floor": {"min_vram_mb": 1000}}
    found = violations({}, placement=placement, params=params)
    assert found[0]["rule"] == "placement_floor"
    assert found[0]["failure_reason"] == "unsupported_config"
    assert "min_vram_mb" in found[0]["excerpt"]
    # At the floor passes (only below is rejected).
    at_floor = {"vram_peak_mb": 1000.0, "ram_peak_mb": 5000.0}
    assert violations({}, placement=at_floor, params=params) == []
    above = {"vram_peak_mb": 1200.0, "ram_peak_mb": 5000.0}
    assert violations({}, placement=above, params=params) == []
    # The floor is configurable per experiment.
    assert violations({}, placement=placement,
                      params={"placement_floor": {"min_vram_mb": 500}}) == []
    # Skipped when the estimate is unavailable (header unreadable).
    assert violations({}, placement=None, params=params) == []


def test_vram_usage_band():
    budgets = {"vram_budget_mb": 1000, "ram_budget_mb": 10000}
    # Inert until the experiment sets a band (no default entry).
    near_cap = {"vram_peak_mb": 950.0, "ram_peak_mb": 1.0}
    assert violations({}, placement=near_cap, budgets=budgets) == []
    # Upper bound only: skip configs that crowd the budget (95% of budget).
    params = {"vram_usage_band": {"max_pct": 90}}
    found = violations({}, placement=near_cap, budgets=budgets, params=params)
    assert found[0]["rule"] == "vram_usage_band"
    assert found[0]["failure_reason"] == "unsupported_config"
    assert "above 90%" in found[0]["excerpt"]
    # Below the cap passes; exactly at the cap passes (only above is rejected).
    below_cap = {"vram_peak_mb": 850.0, "ram_peak_mb": 1.0}
    assert violations({}, placement=below_cap, budgets=budgets, params=params) == []
    at_cap = {"vram_peak_mb": 900.0, "ram_peak_mb": 1.0}
    assert violations({}, placement=at_cap, budgets=budgets, params=params) == []
    # Lower bound: also skip under-used configs (likely slower, more offload).
    both = {"vram_usage_band": {"min_pct": 90, "max_pct": 100}}
    assert violations({}, placement=near_cap, budgets=budgets, params=both) == []
    under = {"vram_peak_mb": 800.0, "ram_peak_mb": 1.0}
    found = violations({}, placement=under, budgets=budgets, params=both)
    assert found[0]["rule"] == "vram_usage_band"
    assert "below 90%" in found[0]["excerpt"]
    assert "likely slower" in found[0]["excerpt"]
    # The band is measured against the raw budget; placement_budget owns the
    # margin-adjusted hard cap (95% of 1000, not of 800).
    found = violations({}, placement=near_cap, budgets=budgets,
                       margin_mb=200, params=params)
    assert "vram_usage_band" in rule_ids(found)
    band = next(v for v in found if v["rule"] == "vram_usage_band")
    assert "95.0%" in band["excerpt"]
    # Skipped when placement or budgets are unavailable (mirrors placement_budget).
    assert violations({}, placement=None, budgets=budgets, params=params) == []
    assert violations({}, placement=near_cap, budgets=None, params=params) == []


def test_reasoning_capability():
    assert violations({"reasoning_format": "deepseek",
                       "reasoning_effort": "xhigh"}) == []
    missing = {t: {k: False for k in full_capabilities()["llama-server"]}
               for t in ("llama-server", "llama-bench", "llama-perplexity")}
    found = violations({"reasoning_format": "deepseek"}, capabilities=missing)
    assert found[0]["rule"] == "reasoning_capability"
    # Keys outside ACCEPTS are never checked here (M2 capability gate owns them).
    assert violations({"not_a_real_key": 1}) == []


def test_spec_capability():
    assert violations({"spec_type": "draft"}) == []
    assert violations({"spec_type": "draft-mtp"}, mtp_layers=1) == []
    found = violations({"spec_type": "draft-mtp"})  # mtp_layers None
    assert found[0]["rule"] == "spec_capability"
    assert "mtp_layers" in found[0]["excerpt"]
    found = violations({"spec_type": ["draft", "draft-mtp"]}, mtp_layers=0)
    assert found[0]["rule"] == "spec_capability"
    missing = {t: {k: k != "spec_type" for k in full_capabilities()["llama-server"]}
               for t in ("llama-server", "llama-bench", "llama-perplexity")}
    found = violations({"spec_type": "draft"}, capabilities=missing)
    assert found[0]["rule"] == "spec_capability"


def test_spec_draft_needs_spec_type():
    # MTP on + draft settings: valid.
    assert violations({"spec_type": "draft-mtp", "spec_draft_n_max": 4,
                       "spec_draft_p_min": 0.0}, mtp_layers=1) == []
    # Off — explicit or absent (llama.cpp's default is none) — any draft
    # setting fails fast: it would be silently ignored, measuring the off case
    # under a draft-setting label.
    for extra in ({"spec_type": "none"}, {}):
        found = violations({**extra, "spec_draft_n_max": 4})
        assert found[0]["rule"] == "spec_draft_needs_spec_type"
        assert "spec_draft_n_max" in found[0]["excerpt"]
    # Off + no draft settings: valid (the MTP-off comparison configs).
    assert violations({"spec_type": "none"}) == []
    assert violations({}) == []
    # A list spec type with any non-none entry counts as on.
    assert violations({"spec_type": ["none", "draft-mtp"], "spec_draft_n_max": 2},
                      mtp_layers=1) == []
    assert violations({"spec_type": ["none"], "spec_draft_n_max": 2})[0]["rule"] \
        == "spec_draft_needs_spec_type"


def test_rule_params_from_strategy():
    strategy = {"type": "grid", "validity": {
        "rule_set": RULE_SET_VERSION,
        "rules": {"n_ctx_covers_prompts": {"n_gen": 64}},
    }}
    assert rule_params_from_strategy(strategy) == {
        "n_ctx_covers_prompts": {"n_gen": 64}}
    assert rule_params_from_strategy(None) == {}
    assert rule_params_from_strategy({"type": "grid"}) == {}
    # Unknown ids are ignored by validate_config (merged params only).
    assert violations({}, params={"unknown_rule": {"x": 1}}) == []


def test_multiple_violations_all_reported():
    found = violations({"n_batch": 1024, "n_ubatch": 2048, "device": "ROCm9"},
                       device="ROCm9")
    assert rule_ids(found) == ["n_ubatch_le_n_batch", "device_valid"]