"""Starting-point builder tests (plan-simple-mode phase 2).

Synthesized GGUF models (``fakes.write_gguf`` — header-only reads, nothing
loads a model) cover the four shapes the plan names: dense, MoE, MTP and one
that cannot fit. Budgets are explicit ints, so no machine state is read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fakes import write_gguf
from lbl.services.start_point import build_start_point

VRAM_BUDGET_MB = 15000
RAM_BUDGET_MB = 25000

DENSE_META: dict[str, Any] = {
    "general.architecture": "testarch",
    "testarch.block_count": 2,
    "testarch.context_length": 4096,
    "testarch.attention.head_count_kv": 2,
    "testarch.attention.key_length": 128,
    "testarch.attention.value_length": 128,
}
DENSE_TENSORS = [
    ("token_embd.weight", [256, 100], 0, b"\0" * 102400),
    ("blk.0.attn_q.weight", [256, 256], 14, b"\1" * 1024),
    ("blk.1.attn_q.weight", [256, 256], 14, b"\2" * 1024),
]

MOE_META: dict[str, Any] = {
    **DENSE_META,
    "testarch.expert_count": 8,
    "testarch.expert_used_count": 2,
}
MOE_TENSORS = [
    ("token_embd.weight", [256, 100], 0, b"\0" * 102400),
    ("blk.0.ffn_up_exps.weight", [512, 256], 14, b"\2" * 512),
    ("blk.1.ffn_gate_exps.weight", [512, 256], 14, b"\3" * 512),
]

MTP_META: dict[str, Any] = {**DENSE_META, "testarch.nextn_predict_layers": 1}
MTP_TENSORS = [
    *DENSE_TENSORS,
    ("blk.1.nextn_proj.weight", [256, 256], 14, b"\4" * 1024),
]


def model_row(tmp_path: Path, name: str, meta: dict[str, Any],
              tensors: list[tuple]) -> dict[str, Any]:
    """Model row in the shape ``services.models.scan_model_dir`` produces."""
    model_dir = tmp_path / name
    model_dir.mkdir()
    shard = model_dir / "model.gguf"
    write_gguf(shard, meta, tensors)
    return {"path": str(model_dir), "shard_paths": [str(shard)], "sidecar_files": []}


def test_dense_model_starting_settings(tmp_path):
    row = model_row(tmp_path, "dense", DENSE_META, DENSE_TENSORS)
    result = build_start_point(row, vram_budget_mb=VRAM_BUDGET_MB,
                               ram_budget_mb=RAM_BUDGET_MB)
    settings = result["settings"]
    assert settings["n_gpu_layers"] == "all"
    assert settings["flash_attn"] == "on"
    assert settings["type_k"] == "q8_0"
    assert settings["type_v"] == "q8_0"
    assert settings["n_batch"] == 1024
    assert settings["n_ubatch"] == 1024
    # Dense: no expert-placement or speculative-decoding axes.
    assert "n_cpu_moe" not in settings
    assert "moe_cache_mib" not in settings
    assert "spec_type" not in settings
    assert result["fits"] is True
    assert result["estimate"]["vram_peak_mb"] <= VRAM_BUDGET_MB


def test_dense_model_cache_quality_choice(tmp_path):
    row = model_row(tmp_path, "dense", DENSE_META, DENSE_TENSORS)
    result = build_start_point(row, vram_budget_mb=VRAM_BUDGET_MB,
                               ram_budget_mb=RAM_BUDGET_MB, cache_quality="f16")
    assert result["settings"]["type_k"] == "f16"
    assert result["settings"]["type_v"] == "f16"


def test_moe_model_gets_expert_cache_and_smallest_offload(tmp_path):
    row = model_row(tmp_path, "moe", MOE_META, MOE_TENSORS)
    result = build_start_point(row, vram_budget_mb=VRAM_BUDGET_MB,
                               ram_budget_mb=RAM_BUDGET_MB)
    settings = result["settings"]
    assert settings["moe_cache_mib"] == 1024
    # Fits at offload 0, so 0 IS the smallest offload that fits: the scan must
    # not overshoot. (With moe_cache_mib set, the estimate adds the host
    # experts back to VRAM — placement.py's calibrated model — so offload only
    # lowers the peak once host experts exceed the cache.)
    assert settings["n_cpu_moe"] == 0
    assert result["fits"] is True


def test_mtp_model_gets_draft_settings(tmp_path):
    row = model_row(tmp_path, "mtp", MTP_META, MTP_TENSORS)
    result = build_start_point(row, vram_budget_mb=VRAM_BUDGET_MB,
                               ram_budget_mb=RAM_BUDGET_MB)
    settings = result["settings"]
    assert settings["spec_type"] == "draft-mtp"
    assert settings["spec_draft_n_max"] == 4
    assert settings["spec_draft_p_min"] == 0.2
    # MTP heads alone do not make a model MoE.
    assert "n_cpu_moe" not in settings
    assert result["fits"] is True


def test_model_that_cannot_fit(tmp_path):
    # Budget below the estimator's fixed overhead: no offload can fit.
    row = model_row(tmp_path, "moe", MOE_META, MOE_TENSORS)
    result = build_start_point(row, vram_budget_mb=100, ram_budget_mb=RAM_BUDGET_MB)
    assert result["fits"] is False
    # The scan exhausted: maximum offload, and the estimate is still reported.
    assert result["settings"]["n_cpu_moe"] == 2
    assert result["estimate"] is not None


def test_larger_context_raises_the_offload(tmp_path):
    # About 1.2 GB of experts per layer, more than the 1024 MiB expert cache.
    big = [
        ("token_embd.weight", [256, 100], 0, b"\0" * 102400),
        ("blk.0.ffn_up_exps.weight", [65536, 32768], 14, b"\2" * 512),
        ("blk.1.ffn_up_exps.weight", [65536, 32768], 14, b"\3" * 512),
    ]
    row = model_row(tmp_path, "big-moe", MOE_META, big)

    def start(budget: int, n_ctx: int) -> dict[str, Any]:
        return build_start_point(row, vram_budget_mb=budget,
                                 ram_budget_mb=RAM_BUDGET_MB, n_ctx=n_ctx)

    small = start(VRAM_BUDGET_MB, 4096)
    assert small["settings"]["n_cpu_moe"] == 0
    # A budget that just fits the small context must offload for the large one.
    large = start(int(small["estimate"]["vram_peak_mb"]) + 1, 1_048_576)
    assert large["settings"]["n_ctx"] == 1_048_576
    assert large["settings"]["n_cpu_moe"] > 0
