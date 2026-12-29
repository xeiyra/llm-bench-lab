"""Placement estimator tests (plan-m4 A4): arithmetic pinned to a
hand-computed calibration table, every branch covered (expert/non-expert
split, moe_cache adds-to-VRAM, nkvo, mmproj, L=0, MTP exclusion, hybrid KV,
unknown cache type), budgets resolved hermetically from an injected proc root.
Fully offline: synthetic GGUF headers only; no real model bytes, no tensor
data, no subprocesses.

Calibration table (hand-computed, MiB-exact). Synthetic model facts:
n_layer=4, head_count_kv=2, key_length=64, value_length=64. Tensors:

    token_embd.weight            1 MiB   base (non-block) -> host RAM
    blk.0.attn_q.weight          1 MiB   nonexpert[0]
    blk.0.ffn_up_exps.weight     2 MiB   expert[0]
    blk.1.ffn_gate_exps.weight   2 MiB   expert[1]
    blk.2.attn_k.weight          1 MiB   nonexpert[2]
    blk.2.ffn_down_exps.weight   4 MiB   expert[2]
    blk.3.ffn_up_exps_share.weight 1 MiB shexp -> nonexpert[3]
    blk.3.attn_v.weight          1 MiB   nonexpert[3]

expert = [2, 2, 4, 0], nonexpert = [1, 0, 1, 2], base = 1 (token_embd).
No ``.nextn.`` tensors -> no MTP block. Dense facts (no recurrent_layers) ->
every layer caches KV. KV per token (f16 K+V): 4*2*64*2 + 4*2*64*2 = 2048 B;
n_ctx=1024 -> 2 MiB. BASE_CONFIG leaves ``parallel``/``n_ubatch`` unset, so
AUTO_SLOTS=4 and n_ubatch=512: compute = COMPUTE_BASE_MB + 1024*512*2*4/MiB
= 640 + 4 = 644. VRAM overhead 316, process overhead 512.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fakes import MEMINFO_FIXTURE, make_fake_proc_root, make_synthetic_model_dir
from lbl import placement
from lbl.db import connect
from lbl.placement import (
    COMPUTE_BASE_MB,
    KV_BYTES_PER_WEIGHT,
    PROCESS_OVERHEAD_MB,
    VRAM_OVERHEAD_MB,
    estimate_for_model,
    estimate_placement,
    kv_bytes,
    read_memtotal_mb,
    read_model_header,
    resolve_budgets,
    resolve_layers,
    split_layer_bytes,
)
from lbl.services.models import scan_model_dir
from m2_support import make_test_config

MIB = 1024 * 1024

FACTS = {"n_layer": 4, "head_count_kv": 2, "key_length": 64, "value_length": 64}

TENSORS = [
    {"name": "token_embd.weight", "n_bytes": 1 * MIB},
    {"name": "blk.0.attn_q.weight", "n_bytes": 1 * MIB},
    {"name": "blk.0.ffn_up_exps.weight", "n_bytes": 2 * MIB},
    {"name": "blk.1.ffn_gate_exps.weight", "n_bytes": 2 * MIB},
    {"name": "blk.2.attn_k.weight", "n_bytes": 1 * MIB},
    {"name": "blk.2.ffn_down_exps.weight", "n_bytes": 4 * MIB},
    {"name": "blk.3.ffn_up_exps_share.weight", "n_bytes": 1 * MIB},  # shexp
    {"name": "blk.3.attn_v.weight", "n_bytes": 1 * MIB},
]

BASE_CONFIG = {"type_k": "f16", "type_v": "f16", "n_ctx": 1024}

# compute_buffers for BASE_CONFIG (parallel unset -> AUTO_SLOTS=4, ub 512).
_COMPUTE = COMPUTE_BASE_MB + 1024 * 512 * 2 * 4 / MIB  # 644.0


# ------------------------------------------------- split + layer resolution

def test_split_layer_bytes_expert_nonexpert_base():
    expert, nonexpert, base = split_layer_bytes(TENSORS, 4)
    assert expert == [2 * MIB, 2 * MIB, 4 * MIB, 0]
    # shexp tensors do NOT match the strict _exps rule -> non-expert weights.
    assert nonexpert == [1 * MIB, 0, 1 * MIB, 2 * MIB]
    assert base == 1 * MIB


def test_resolve_layers_all_auto_none_and_int():
    assert resolve_layers({"n_gpu_layers": "all"}, 4) == 4
    assert resolve_layers({"n_gpu_layers": "auto"}, 4) == 4
    assert resolve_layers({}, 4) == 4
    assert resolve_layers({"n_gpu_layers": 2}, 4) == 2


# ------------------------------------------------- calibration table pins

def test_all_offloaded_no_cache_matches_hand_computed():
    # L=4, C=0, M=0: VRAM = nonexpert(4)+gpu experts(8)+kv(2)+compute(644)+
    #                overhead(316) = 974; RAM = token_embd(1)+overhead(512) = 513.
    result = estimate_placement(FACTS, TENSORS, BASE_CONFIG)
    assert result["vram_peak_mb"] == 974.0
    assert result["ram_peak_mb"] == 513.0
    assert set(result) == {"vram_peak_mb", "ram_peak_mb", "components"}
    components = result["components"]
    assert components["vram"]["weights_nonexpert"] == 4.0
    assert components["vram"]["weights_experts"] == 8.0
    assert components["vram"]["kv_cache"] == 2.0
    assert components["vram"]["compute_buffers"] == _COMPUTE
    assert components["vram"]["vram_overhead"] == VRAM_OVERHEAD_MB
    assert components["ram"]["process_overhead"] == PROCESS_OVERHEAD_MB
    assert components["ram"]["weights_token_embd"] == 1.0
    assert components["ram"].get("weights_experts", 0) == 0


def test_moe_cache_adds_vram_for_host_resident_experts():
    # L=4, C=2, M=1024: host experts = expert[0..2) = 4 MiB; the cache is a
    # VRAM cache for those host experts, so it ADDS min(1024, 4) = 4 MiB to
    # VRAM and leaves the 4 MiB host experts in RAM. GPU experts = expert[2..4)
    # = 4 MiB stay in VRAM. VRAM = 4+4+4+2+644+316 = 974; RAM = 1+4+512 = 517.
    config = {**BASE_CONFIG, "n_cpu_moe": 2, "moe_cache_mib": 1024}
    result = estimate_placement(FACTS, TENSORS, config)
    assert result["vram_peak_mb"] == 974.0
    assert result["ram_peak_mb"] == 517.0
    assert result["components"]["vram"]["moe_cache"] == 4.0
    assert result["components"]["vram"]["weights_experts"] == 4.0
    assert result["components"]["ram"]["weights_experts"] == 4.0


def test_moe_cache_smaller_than_host_experts_caps_at_cache():
    # L=4, C=2, M=2: min(2, 4) = 2 MiB cache in VRAM; host experts (4 MiB) stay
    # in RAM. VRAM = 4+4+2+2+644+316 = 972; RAM = 1+4+512 = 517.
    config = {**BASE_CONFIG, "n_cpu_moe": 2, "moe_cache_mib": 2}
    result = estimate_placement(FACTS, TENSORS, config)
    assert result["components"]["vram"]["moe_cache"] == 2.0
    assert result["components"]["ram"]["weights_experts"] == 4.0
    assert result["vram_peak_mb"] == 972.0
    assert result["ram_peak_mb"] == 517.0


def test_zero_gpu_layers_puts_everything_in_ram():
    # L=0: non-expert (4 MiB) + all experts (8 MiB) + token_embd (1 MiB) -> RAM;
    # KV stays VRAM. VRAM = 2 + 644 + 316 = 962; RAM = 4 + 8 + 1 + 512 = 525.
    config = {**BASE_CONFIG, "n_gpu_layers": 0}
    result = estimate_placement(FACTS, TENSORS, config)
    assert result["vram_peak_mb"] == 962.0
    assert result["ram_peak_mb"] == 525.0
    assert result["components"]["ram"]["weights_nonexpert"] == 4.0
    assert result["components"]["ram"]["weights_experts"] == 8.0
    assert result["components"]["ram"]["weights_token_embd"] == 1.0
    assert "weights_nonexpert" not in result["components"]["vram"]


def test_nkvo_moves_kv_to_ram():
    config = {**BASE_CONFIG, "nkvo": True}
    result = estimate_placement(FACTS, TENSORS, config)
    assert result["components"]["vram"].get("kv_cache") is None
    assert result["components"]["ram"]["kv_cache"] == 2.0
    assert result["vram_peak_mb"] == 4 + 8 + _COMPUTE + VRAM_OVERHEAD_MB  # 972
    assert result["ram_peak_mb"] == 1 + 2 + PROCESS_OVERHEAD_MB  # 515


def test_mmproj_counted_only_when_config_sets_it():
    sidecars = [{"kind": "mmproj", "bytes": 2 * MIB}, {"kind": "ple", "bytes": 99 * MIB}]
    # Not set in config -> never counted (ple sidecars are SSD-read anyway).
    plain = estimate_placement(FACTS, TENSORS, BASE_CONFIG, sidecars=sidecars)
    assert "mmproj" not in plain["components"]["vram"]
    assert plain["vram_peak_mb"] == 974.0
    # Set + default offload -> VRAM.
    on = estimate_placement(FACTS, TENSORS, {**BASE_CONFIG, "mmproj": "mmproj.gguf"},
                            sidecars=sidecars)
    assert on["components"]["vram"]["mmproj"] == 2.0
    assert on["vram_peak_mb"] == 976.0
    # Set + offload off -> RAM.
    off = estimate_placement(FACTS, TENSORS,
                             {**BASE_CONFIG, "mmproj": "mmproj.gguf", "mmproj_offload": False},
                             sidecars=sidecars)
    assert off["components"]["ram"]["mmproj"] == 2.0
    assert off["ram_peak_mb"] == 515.0
    assert off["vram_peak_mb"] == 974.0


# ------------------------------------------------- MTP / hybrid branches

HYBRID_FACTS = {
    "n_layer": 4,
    "head_count_kv": 2,
    "key_length": 64,
    "value_length": 64,
    "recurrent_layers": [True, False, True, True],  # layer 1 attention; blk.3 is MTP
    "indexer_key_length": 32,
    "ssm_state_size": 128,
    "ssm_inner_size": 4096,
}

HYBRID_TENSORS = [
    {"name": "token_embd.weight", "n_bytes": 1 * MIB},
    {"name": "blk.0.attn_q.weight", "n_bytes": 1 * MIB},
    {"name": "blk.0.ffn_up_exps.weight", "n_bytes": 2 * MIB},
    {"name": "blk.1.attn_k.weight", "n_bytes": 1 * MIB},
    {"name": "blk.1.ffn_gate_exps.weight", "n_bytes": 2 * MIB},
    {"name": "blk.2.attn_v.weight", "n_bytes": 1 * MIB},
    {"name": "blk.2.ffn_down_exps.weight", "n_bytes": 2 * MIB},
    # MTP/nextn block (index 3 < n_layer): excluded without spec_type.
    {"name": "blk.3.nextn.hc_head_norm.weight", "n_bytes": 5 * MIB},
]


def test_mtp_block_excluded_without_spec_type():
    # blk.3 has a .nextn. tensor -> MTP block; its 5 MiB is excluded from the
    # weights when no spec_type is set, included when it is.
    no_spec = estimate_placement(HYBRID_FACTS, HYBRID_TENSORS, BASE_CONFIG)
    with_spec = estimate_placement(HYBRID_FACTS, HYBRID_TENSORS,
                                   {**BASE_CONFIG, "spec_type": "nextn"})
    assert with_spec["vram_peak_mb"] - no_spec["vram_peak_mb"] == pytest.approx(5.0, abs=0.01)


def test_hybrid_kv_caches_only_attention_layers():
    # recurrent_layers = [T, F, T, T]: only layer 1 caches KV (blk.3 is MTP).
    # f16 K+V per attention layer = 2*64*2 + 2*64*2 = 512 B; indexer K = 2*32*2
    # = 128 B. n_ctx=1024 -> (512 + 128) * 1024 = 655360 B.
    kv = kv_bytes(HYBRID_FACTS, {"type_k": "f16", "type_v": "f16", "n_ctx": 1024},
                  HYBRID_TENSORS)
    assert kv == (512 + 128) * 1024


def test_recurrent_state_scaled_by_parallel():
    # recurrent layers excluding MTP = [0, 2] (2 layers); state 128 x inner 4096
    # x f32 = 2 MiB/layer/seq. parallel 1 -> 4 MiB; parallel 4 -> 16 MiB.
    one = estimate_placement(HYBRID_FACTS, HYBRID_TENSORS,
                             {**BASE_CONFIG, "parallel": 1})
    four = estimate_placement(HYBRID_FACTS, HYBRID_TENSORS,
                              {**BASE_CONFIG, "parallel": 4})
    assert one["components"]["vram"]["recurrent_state"] == 4.0
    assert four["components"]["vram"]["recurrent_state"] == 16.0


# ------------------------------------------------- KV bytes pins

def test_kv_bytes_per_weight_table():
    assert KV_BYTES_PER_WEIGHT["f32"] == 4.0
    assert KV_BYTES_PER_WEIGHT["f16"] == 2.0
    assert KV_BYTES_PER_WEIGHT["q8_0"] == pytest.approx(34 / 32)
    # q6_k: 210 B per 256 elements per the ggml static_assert
    # (ggml-common.h:380, QK_K=256 at :89: 2 + 16 + 192 = 210).
    assert KV_BYTES_PER_WEIGHT["q6_k"] == pytest.approx(210 / 256)
    assert KV_BYTES_PER_WEIGHT["q5_1"] == pytest.approx(24 / 32)


def test_kv_bytes_spec_02_reference_figures():
    # Real-model dims (41 layers, 2 kv heads, 256 key/val length) with the
    # SPEC 0.2 cache types at the stated contexts; hand-computed byte pins
    # that reproduce SPEC 0.2's 8.51 / 3.84 / 2.56 GiB figures.
    dims = {"n_layer": 41, "head_count_kv": 2, "key_length": 256, "value_length": 256}
    # q8_0 @ 204800: per token 41*2*256*(34/32)*2 = 44608 B -> 8.508 GiB
    assert kv_bytes(dims, {"type_k": "q8_0", "type_v": "q8_0", "n_ctx": 204800}) == 9_135_718_400
    # q5_1 @ 131072: per token 41*2*256*(24/32)*2 = 31488 B -> 3.844 GiB
    assert kv_bytes(dims, {"type_k": "q5_1", "type_v": "q5_1", "n_ctx": 131072}) == 4_127_195_136
    # f16 @ 32768: per token 41*2*256*2*2 = 83968 B -> 2.562 GiB
    assert kv_bytes(dims, {"type_k": "f16", "type_v": "f16", "n_ctx": 32768}) == 2_751_463_424


def test_kv_bytes_unknown_type_is_f32_and_missing_ctx_uses_bench_depth():
    dims = {"n_layer": 1, "head_count_kv": 1, "key_length": 1, "value_length": 1}
    f32 = kv_bytes(dims, {"type_k": "q99_who", "type_v": "q99_who"})
    assert f32 == 2 * 4 * placement.BENCH_MAX_DEPTH  # K+V f32, no n_ctx -> 32768
    assert placement.BENCH_MAX_DEPTH == 32768


def test_kv_bytes_per_layer_head_count_kv_array():
    # Hybrid-style per-layer head_count_kv (gemma4): layer i uses head_kv[i].
    # Dense facts -> every layer caches; the indexer K-only cache follows the
    # same per-layer heads.
    dims = {"n_layer": 2, "head_count_kv": [2, 1], "key_length": 64,
            "value_length": 64, "indexer_key_length": 32}
    # per token: layer0 2*64*2 + 2*64*2 = 512; layer1 1*64*2 + 1*64*2 = 256;
    # indexer layer0 2*32*2 = 128, layer1 1*32*2 = 64 -> 960 B; n_ctx=100.
    assert kv_bytes(dims, {"type_k": "f16", "type_v": "f16", "n_ctx": 100}) == 96_000


def test_kv_bytes_head_count_kv_array_length_mismatch_raises():
    dims = {"n_layer": 4, "head_count_kv": [2, 1], "key_length": 64,
            "value_length": 64}
    with pytest.raises(ValueError, match="head_count_kv array length 2 != n_layer 4"):
        kv_bytes(dims, {"type_k": "f16", "type_v": "f16", "n_ctx": 100})


# ------------------------------------------------- ISWA sliding-window split

# Muse Glimmer model-26 finding (llama-kv-cache-iswa.cpp:69-105): pattern True
# = SWA layer with a window-sized cache; False = full-context global layer.
# Synthetic facts: 4 layers, head_kv 2, key/val 64, f16 -> 512 B/layer/token.
ISWA_FACTS = {**FACTS, "sliding_window": 256,
              "sliding_window_pattern": [True, False, True, True]}
ISWA_CONFIG = {"type_k": "f16", "type_v": "f16", "n_ctx": 1024}


def test_kv_bytes_iswa_split_sliding_window():
    # Layer 1 global (full ctx); layers 0/2/3 window-sized:
    # parallel 1 -> cells = min(1024, 256*1 + 512) = 768 (GGML_PAD-exact);
    #   KV = 1*512*1024 + 3*512*768 = 1703936.
    # parallel unset -> AUTO_SLOTS 4 -> cells = min(1024, 256*4 + 512) = 1024;
    #   KV = 4*512*1024 = 2097152 (the window cache scales with the sequence
    #   count; this assert also fails if seqs were hardcoded to 1).
    assert kv_bytes(ISWA_FACTS, {**ISWA_CONFIG, "parallel": 1}) == 1_703_936
    assert kv_bytes(ISWA_FACTS, ISWA_CONFIG) == 2_097_152


def test_kv_bytes_iswa_window_cache_padded_to_256():
    # GGML_PAD(cells, 256) on the window cache: window 64 + ubatch 512 = 576
    # raw cells -> 768 padded (unpadded would be 512*1024 + 3*512*576).
    facts = {**FACTS, "sliding_window": 64,
             "sliding_window_pattern": [True, False, True, True]}
    kv = kv_bytes(facts, {**ISWA_CONFIG, "parallel": 1})
    assert kv == 512 * 1024 + 3 * 512 * 768
    # Window >= ctx: min(n_ctx, ...) caps at the full-context size.
    capped = kv_bytes(facts, {**ISWA_CONFIG, "n_ctx": 256, "parallel": 1})
    assert capped == 4 * 512 * 256


def test_kv_bytes_iswa_requires_both_keys():
    # The ISWA split applies only when facts carry BOTH sliding_window and
    # sliding_window_pattern; either key alone keeps the dense estimate
    # (Qwen4 has no sliding-window keys -> byte-identical).
    dense = 4 * 512 * 1024
    win_only = {**FACTS, "sliding_window": 2048}
    pat_only = {**FACTS, "sliding_window_pattern": [True, False, True, True]}
    assert kv_bytes(win_only, ISWA_CONFIG) == dense
    assert kv_bytes(pat_only, ISWA_CONFIG) == dense


# ------------------------------------------------- header reads + budgets

def test_read_model_header_reads_synthetic_shard_only(tmp_path):
    model_dir = make_synthetic_model_dir(tmp_path / "model")
    row = scan_model_dir(model_dir)
    assert row is not None
    tensors, facts = read_model_header(row)
    # Only the weight shard is a shard; ngram table + mmproj are sidecars.
    assert [t["name"] for t in tensors] == [
        "token_embd.weight", "blk.0.attn_q.weight",
        "blk.0.ffn_up_exps.weight", "blk.1.ffn_gate_exps.weight",
    ]
    assert facts["n_layer"] == 2
    assert facts["head_count_kv"] == 2
    assert facts["key_length"] == 128
    assert facts["value_length"] == 128


def test_read_model_header_unreadable_returns_none_pair(tmp_path):
    tensors, facts = read_model_header({"shard_paths": [str(tmp_path / "missing.gguf")]})
    assert tensors is None
    assert facts is None
    tensors, facts = read_model_header({"shard_paths": []})
    assert tensors is None and facts is None


def test_estimate_for_model_none_when_header_unreadable(tmp_path):
    assert estimate_for_model({"shard_paths": [str(tmp_path / "missing.gguf")]},
                              BASE_CONFIG) is None


def test_estimate_for_model_on_scanned_model(tmp_path):
    model_dir = make_synthetic_model_dir(tmp_path / "model")
    row = scan_model_dir(model_dir)
    result = estimate_for_model(row, {"n_ctx": 512, "type_k": "f16", "type_v": "f16"})
    assert result is not None
    assert set(result) == {"vram_peak_mb", "ram_peak_mb", "components"}


def test_read_memtotal_mb_from_injected_proc_root(tmp_path):
    proc_root = make_fake_proc_root(tmp_path / "proc", meminfo=MEMINFO_FIXTURE)
    # MEMINFO_FIXTURE: MemTotal 31935772 kB -> 31187 MiB
    assert read_memtotal_mb(proc_root) == 31935772 // 1024


def test_resolve_budgets_hermetic(tmp_path):
    proc_root = make_fake_proc_root(tmp_path / "proc", meminfo=MEMINFO_FIXTURE)
    config = make_test_config(tmp_path)  # vram_reserve_mb 512, ram_reserve_mb 6144
    device = {"device": "ROCm0", "vram_mb": 16368, "is_igpu": False}
    budgets = resolve_budgets(config, device, proc_root)
    assert budgets == {"vram_budget_mb": 16368 - 512,
                       "ram_budget_mb": 31935772 // 1024 - 6144}
    # Missing device or missing vram -> None (budget rule skips).
    assert resolve_budgets(config, None, proc_root) is None
    assert resolve_budgets(config, {"device": "x"}, proc_root) is None


def test_trial_placement_roundtrips_through_repo(tmp_path):
    # Migration 004: placement column stores JSON, NULL when not computed.
    config = make_test_config(tmp_path)
    Path(config.data_dir).mkdir(parents=True, exist_ok=True)
    conn = connect(Path(config.data_dir) / "lbl.db")
    try:
        from lbl.db import bootstrap
        bootstrap(conn)
        from lbl.db.repo import create_experiment, get_trial, insert_trial
        experiment_id = create_experiment(conn, {
            "name": "placement-roundtrip", "description": "", "model_ids": [],
            "build_id": None, "devices": [],
        })
        estimate = estimate_placement(FACTS, TENSORS, BASE_CONFIG)
        trial_id = insert_trial(conn, {
            "experiment_id": experiment_id, "config": {}, "placement": estimate})
        plain_id = insert_trial(conn, {
            "experiment_id": experiment_id, "config": {}})
        assert get_trial(conn, trial_id)["placement"] == estimate
        assert get_trial(conn, plain_id)["placement"] is None
        # JSON must not be "{}" for unestimated trials.
        raw = conn.execute("SELECT placement FROM trials WHERE id = ?",
                           (plain_id,)).fetchone()[0]
        assert raw is None
        assert json.loads(conn.execute("SELECT placement FROM trials WHERE id = ?",
                                       (trial_id,)).fetchone()[0]) == estimate
    finally:
        conn.close()