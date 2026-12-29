"""GGUF model-fact primitives (S7 core layer): the tensor regexes and
extract_facts shared by services.models and placement without
either package importing the other."""

from __future__ import annotations

import re
from typing import Any

EXPERT_TENSOR_RE = re.compile(r"\.ffn_(up|gate|down)_exps\.weight$")
BLK_TENSOR_RE = re.compile(r"^blk\.(\d+)\.")


def _arch_prefix(meta: dict[str, Any]) -> str | None:
    for key in meta:
        if key.endswith(".block_count") and key != "GGUF.block_count":
            return key[: -len(".block_count")]
    return None


def extract_facts(info: dict[str, Any]) -> dict[str, Any]:
    """Model facts from one parsed GGUF (same values as moe_sweep prior art)."""
    meta, tensors, sizes = info["meta"], info["tensors"], info["sizes"]
    prefix = _arch_prefix(meta)

    def g(key: str) -> Any:
        return meta.get(f"{prefix}.{key}") if prefix else None

    n_layer = g("block_count")
    head_kv = g("attention.head_count_kv")
    key_len = g("attention.key_length")
    val_len = g("attention.value_length")
    kv_elems = None
    if None not in (n_layer, head_kv, key_len, val_len):
        if isinstance(head_kv, (list, tuple)):
            # Per-layer KV head counts (hybrid architectures): sum per layer,
            # never list repetition (a repeated list once leaked into the
            # persisted model metadata as a multi-million-element array).
            kv_elems = sum(h * (key_len + val_len) for h in head_kv)
        else:
            kv_elems = n_layer * (head_kv * key_len + head_kv * val_len)

    n_expert = g("expert_count")
    is_moe = bool(n_expert) or any(EXPERT_TENSOR_RE.search(t["name"]) for t in tensors)
    return {
        "arch": meta.get("general.architecture") or prefix,
        "n_layer": n_layer,
        # Per-head KV dims (M4 placement estimator: K/V bytes split by cache
        # type when type_k/type_v differ; additive keys, existing consumers
        # keep working).
        "head_count_kv": head_kv,
        "key_length": key_len,
        "value_length": val_len,
        "n_expert": n_expert,
        "n_expert_used": g("expert_used_count"),
        "n_ctx_train": g("context_length"),
        "kv_elems_per_token": kv_elems,
        "param_count": sum(
            _prod(t["dims"]) for t in tensors
        ),
        "weights_bytes": sum(sizes.values()),
        "moe_bytes_total": sum(
            sizes[t["name"]] for t in tensors if EXPERT_TENSOR_RE.search(t["name"])
        ),
        "mtp_layers": g("nextn_predict_layers"),
        "ple_ngram": g("ple.ngram_size"),
        "is_moe": is_moe,
        # Hybrid-architecture metadata (M4 placement estimator). Absent on
        # dense models -> the estimator falls back to "every layer caches KV".
        "full_attention_interval": g("full_attention_interval"),
        "recurrent_layers": g("attention.recurrent_layers"),
        # Sliding-window attention (ISWA; llama-kv-cache-iswa.cpp, Muse Glimmer
        # model-26 finding): window size and the per-layer SWA pattern (True =
        # window layer). The estimator splits KV into full-context and
        # window-sized caches only when BOTH keys are present; models without
        # the pattern keep the dense "every layer caches KV" estimate.
        "sliding_window": g("attention.sliding_window"),
        "sliding_window_pattern": g("attention.sliding_window_pattern"),
        "indexer_key_length": g("attention.indexer.key_length"),
        "ssm_state_size": g("ssm.state_size"),
        "ssm_inner_size": g("ssm.inner_size"),
    }


def _prod(dims: list[int]) -> int:
    total = 1
    for dim in dims:
        total *= dim
    return total
