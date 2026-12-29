"""Placement estimator (SPEC §5.3, plan-m4 deliverable 2).

Read-only GGUF header arithmetic that turns an "OOM trial" into a check: for
one candidate config, estimate the VRAM and RAM peaks from per-tensor byte
sizes, the expert/non-expert split, ``n_gpu_layers``/``n_cpu_moe``/
``moe_cache_mib`` placement, KV bytes (``kv_elems × bytes-per-weight × n_ctx``
unless ``nkvo``), mmproj and buffer constants. Output
``{vram_peak_mb, ram_peak_mb, components}`` is shown in review, checked by the
``placement_budget`` validity rule BEFORE launch, and persisted on the trial
(migration 004) for post-hoc comparison against measured peaks.

Model (source-verified against llama.cpp at 451ada150 and calibrated against
the real-server probe peaks):

- ``token_embd.weight`` stays on host RAM (llama.cpp prefetches it); every
  other loaded weight byte offloads to VRAM when at least one layer is
  offloaded. Layers beyond ``n_gpu_layers`` are fully host-resident.
  ``n_gpu_layers`` "all"/"auto"/unset resolves to ``n_layer``.
- ``--n-cpu-moe N`` moves the first N layers' ``ffn_*exps`` experts to host
  RAM (common/arg.cpp ``llm_add_n_cpu_ffn_overrides``). ``--moe-cache-mib`` is
  a VRAM cache for experts that are ALREADY host-resident (llama-moe-cache.cpp
  caches the first ``n_cpu_moe`` layers' experts), so it ADDS
  ``min(cache, host_expert_bytes)`` to VRAM and leaves the host experts in
  RAM. (The pre-live model had this inverted.)
- MTP/nextn blocks (blocks containing ``.nextn.`` tensors, e.g. ``blk.40``)
  are NOT loaded unless ``spec_type`` is set; their bytes are excluded.
- KV cache exists only on attention layers. Hybrid models expose
  ``attention.recurrent_layers`` (True = recurrent, no KV); attention layers
  are the False entries. Dense models (no such metadata) cache every layer.
  K and V split by their own cache type (missing/unknown -> f32); the
  lightning indexer adds a K-only cache per attention layer; ``nkvo`` moves
  the KV cache to RAM. Sliding-window models (``attention.sliding_window`` +
  ``attention.sliding_window_pattern``) split the cache ISWA-style: non-SWA
  layers full context, SWA layers window-sized (llama-kv-cache-iswa.cpp).
- Recurrent (SSM) state adds a per-recurrent-layer buffer scaled by the
  number of parallel sequences (:data:`AUTO_SLOTS` when ``parallel`` unset).
- mmproj counts only when ``mmproj`` is set in the config; ``mmproj_offload``
  (default on) puts it in VRAM, off puts it in RAM.
- ``--ple`` n-gram sidecars are SSD-read and never budgeted (SPEC §5.2).

Buffer constants are calibrated in the live pass (Appendix C item 3); the compute-buffer model is a documented
approximation (the ggml scheduler reserve depends on graph shape, not a clean
closed form), and the runner still catches real OOM at launch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import Config
from .core.meminfo import parse_meminfo
from .core.model_facts import BLK_TENSOR_RE, EXPERT_TENSOR_RE, extract_facts
from .gguf import GGUFError, read_gguf

MIB = 1024 * 1024

# KV cache bytes-per-weight by cache type (SPEC §5.2 type_k/type_v enum).
# f16/q8_0/q5_1 match the verified SPEC 0.2 figures (2.56 / 8.51 / 3.84 GiB
# at the stated contexts). q6_k = 210/256 B per 256 elements: the ggml
# static_assert (ggml-common.h:380, QK_K=256 at :89) gives half d (2 B) +
# scales (QK_K/16 = 16 B) + 3*QK_K/4 (192 B) = 210. Unknown/missing type
# -> f32 (documented).
KV_BYTES_PER_WEIGHT: dict[str, float] = {
    "f32": 4.0, "f16": 2.0, "bf16": 2.0,
    "q8_0": 34 / 32, "q6_k": 210 / 256, "q5_1": 24 / 32,
    "q5_0": 22 / 32, "q4_1": 20 / 32, "q4_0": 18 / 32,
}
DEFAULT_KV_BYTES_PER_WEIGHT = KV_BYTES_PER_WEIGHT["f32"]

# Throughput-only configs carry no n_ctx (bench sizes context from -d/-p/-n);
# the estimator falls back to the experiment largest depth (or BENCH_MAX_DEPTH
# as a final default when depths is absent).
BENCH_MAX_DEPTH = 32768

# Calibrated buffer constants (live pass).
# COMPUTE_BASE_MB: the compute-buffer floor measured at small contexts
# (ctx<=8192 probes sit at ~650 MiB regardless of parallel).
COMPUTE_BASE_MB = 640.0
# The pp-graph attention mask is f16 (2 B/element) over n_kv x n_ubatch cells;
# the ggml scheduler reserve scales it by the sequence count (auto-parallel
# probes grow ~4x). Documented approximation, not a closed form.
COMPUTE_MASK_BYTES_PER_CELL = 2
# VRAM the server holds beyond the component sums (HIP/context overhead),
# measured ~315 MiB across probes.
VRAM_OVERHEAD_MB = 316.0
# Per-process host RAM overhead (thread pools, buffers, allocator).
PROCESS_OVERHEAD_MB = 512.0
# llama-server ``--parallel auto`` slot count on this machine (measured: auto
# resolves to 4, kv_unified=true). Used when a config leaves ``parallel`` unset.
AUTO_SLOTS = 4

TOKEN_EMBD_NAME = "token_embd.weight"


def _mib(nbytes: int | float) -> float:
    return nbytes / MIB


def resolve_layers(config: dict[str, Any], n_layer: int) -> int:
    """``n_gpu_layers`` -> integer layer count. "all"/"auto"/None -> n_layer
    (the conservative reading: every layer offloaded)."""
    value = config.get("n_gpu_layers")
    if value in (None, "auto", "all"):
        return n_layer
    return int(value)


def split_layer_bytes(tensors: list[dict[str, Any]], n_layer: int
                      ) -> tuple[list[int], list[int], int]:
    """Per-layer (expert, non-expert) bytes + base (non-block) bytes.

    Strict ``_exps.weight$`` match for the MoE expert pool; ``shexp`` tensors
    (``ffn_*_exps_share.weight``) do NOT match and count as non-expert weights
    (plan-m4 P3). Expert-named tensors outside a block, and everything not
    inside ``blk.N.``, is base."""
    expert = [0] * n_layer
    nonexpert = [0] * n_layer
    base = 0
    for tensor in tensors:
        name = tensor["name"]
        n_bytes = tensor["n_bytes"]
        block = BLK_TENSOR_RE.match(name)
        layer = int(block.group(1)) if block else None
        if EXPERT_TENSOR_RE.search(name) and layer is not None and layer < n_layer:
            expert[layer] += n_bytes
        elif layer is not None and layer < n_layer:
            nonexpert[layer] += n_bytes
        else:
            base += n_bytes
    return expert, nonexpert, base


def _mtp_blocks(tensors: list[dict[str, Any]]) -> set[int]:
    """Block indices carrying a ``.nextn.`` (MTP/nextn) tensor. These load only
    with spec decoding (``spec_type`` set); without it their bytes are excluded
    (llama.cpp logs them as unused tensors and ignores them)."""
    blocks: set[int] = set()
    for tensor in tensors:
        if ".nextn." in tensor["name"]:
            block = BLK_TENSOR_RE.match(tensor["name"])
            if block:
                blocks.add(int(block.group(1)))
    return blocks


def _attention_layers(facts: dict[str, Any], n_layer: int,
                      mtp: set[int]) -> list[int]:
    """Layer indices that carry a KV cache. Hybrid models expose
    ``attention.recurrent_layers`` (True = recurrent, no KV cache); the
    attention layers are the False entries. Without that metadata every loaded
    layer caches KV (dense models)."""
    rec = facts.get("recurrent_layers")
    if not rec:
        return [i for i in range(n_layer) if i not in mtp]
    return [i for i, v in enumerate(rec)
            if i < n_layer and not v and i not in mtp]


def _recurrent_layer_count(facts: dict[str, Any], n_layer: int,
                           mtp: set[int]) -> int:
    rec = facts.get("recurrent_layers")
    if not rec:
        return 0
    return sum(1 for i, v in enumerate(rec)
               if i < n_layer and v and i not in mtp)


def _token_embd_bytes(tensors: list[dict[str, Any]]) -> int:
    """``token_embd.weight`` bytes; stays on host RAM (llama.cpp prefetches it)."""
    return sum(t["n_bytes"] for t in tensors if t["name"] == TOKEN_EMBD_NAME)


def _resolve_slots(config: dict[str, Any]) -> int:
    """Parallel sequence count. ``parallel`` unset / "auto" / negative resolves
    to :data:`AUTO_SLOTS` (the server's auto choice on this machine)."""
    value = config.get("parallel")
    if value is None or value == "auto":
        return AUTO_SLOTS
    try:
        value = int(value)
    except (TypeError, ValueError):
        return AUTO_SLOTS
    return AUTO_SLOTS if value < 0 else max(1, value)


def kv_bytes(facts: dict[str, Any], config: dict[str, Any],
             tensors: list[dict[str, Any]] | None = None) -> int:
    """KV cache bytes for the attention layers (K + V) plus the lightning
    indexer K-only cache, times n_ctx.

    Dense models (no ``recurrent_layers``) cache every loaded layer. Hybrid
    models cache only the attention layers. The indexer adds
    ``head_kv x indexer_key_length`` K elements per attention layer (measured
    256 elems/layer/token on the live model). Missing/unknown cache type -> f32.
    ``head_count_kv`` may be a per-layer array (hybrid architectures such as
    gemma4; llama.cpp types the key ``int | Sequence[int]``): layer i then uses
    ``head_kv[i]``, and a length mismatch with ``n_layer`` is a malformed header.

    Sliding-window attention (ISWA; llama-kv-cache-iswa.cpp:69-105, Muse Glimmer
    model-26 finding): when ``sliding_window`` and ``sliding_window_pattern``
    are both present, non-SWA layers keep the full-context base cache and SWA
    layers (pattern True) get a window-sized cache of
    ``min(n_ctx, n_swa x seqs + n_ubatch)`` cells padded to a multiple of 256
    (GGML_PAD); ``seqs`` is the parallel sequence count (:data:`AUTO_SLOTS` when
    unset — the measured kv_unified auto value), ``swa_full`` stays at its
    default false (common/common.h:610). Layers past the pattern end count as
    full-context. Models without both keys keep the byte-identical dense
    estimate (Qwen4 has no sliding-window keys).
    """
    n_layer = facts.get("n_layer") or 0
    head_kv = facts.get("head_count_kv") or 0
    key_len = facts.get("key_length") or 0
    val_len = facts.get("value_length") or 0
    bpw_k = KV_BYTES_PER_WEIGHT.get(config.get("type_k"), DEFAULT_KV_BYTES_PER_WEIGHT)
    bpw_v = KV_BYTES_PER_WEIGHT.get(config.get("type_v"), DEFAULT_KV_BYTES_PER_WEIGHT)
    n_ctx = config.get("n_ctx")
    if not n_ctx:
        # Throughput-only: KV peak = largest bench depth the experiment will use.
        n_ctx = max(config.get("depths") or [BENCH_MAX_DEPTH])

    mtp = _mtp_blocks(tensors) if tensors else set()
    attn = _attention_layers(facts, n_layer, mtp)
    indexer_key_len = facts.get("indexer_key_length")
    if isinstance(head_kv, (list, tuple)):
        # Per-layer KV head counts: layer i uses head_kv[i]. Never multiply the
        # sequence itself (list * int repeats, list * float raises).
        if len(head_kv) != n_layer:
            raise ValueError(
                f"head_count_kv array length {len(head_kv)} != n_layer {n_layer}")
        per_layer = [head_kv[i] * (key_len * bpw_k + val_len * bpw_v)
                     + (head_kv[i] * indexer_key_len * bpw_k if indexer_key_len else 0)
                     for i in attn]
    else:
        per_layer = [head_kv * key_len * bpw_k + head_kv * val_len * bpw_v
                     + (head_kv * indexer_key_len * bpw_k if indexer_key_len else 0)
                     ] * len(attn)

    n_swa = facts.get("sliding_window")
    pattern = facts.get("sliding_window_pattern")
    if n_swa and isinstance(pattern, (list, tuple)) and pattern:
        cells_swa = min(n_ctx, n_swa * _resolve_slots(config)
                        + (config.get("n_ubatch") or 512))
        cells_swa = -(-cells_swa // 256) * 256  # GGML_PAD(cells_swa, 256)
        return int(sum(
            bytes_per_token * (cells_swa if i < len(pattern) and pattern[i] else n_ctx)
            for i, bytes_per_token in zip(attn, per_layer)))
    return int(sum(per_layer) * n_ctx)


def _mmproj_bytes(config: dict[str, Any], sidecars: list[dict[str, Any]]) -> int:
    """mmproj sidecar bytes, counted only when the config sets ``mmproj``."""
    if not config.get("mmproj"):
        return 0
    return sum(int(s.get("bytes") or 0) for s in sidecars
               if isinstance(s, dict) and s.get("kind") == "mmproj")


def _offload_mmproj(config: dict[str, Any]) -> bool:
    """``mmproj_offload`` default on (llama.cpp ``mmproj_use_gpu`` default
    true, common/common.h); off/false -> RAM."""
    value = config.get("mmproj_offload", True)
    return value not in (False, 0, "off", "false", "no")


def _recurrent_state_bytes(facts: dict[str, Any], config: dict[str, Any],
                           tensors: list[dict[str, Any]] | None = None) -> int:
    """Recurrent (SSM) state buffer: one f32 ``state_size x inner_size`` state
    per recurrent layer, scaled by the parallel sequence count. 0 on dense
    models (no ``recurrent_layers`` / no ssm dims)."""
    rec = facts.get("recurrent_layers")
    if not rec:
        return 0
    n_layer = facts.get("n_layer") or 0
    mtp = _mtp_blocks(tensors) if tensors else set()
    n_rec = _recurrent_layer_count(facts, n_layer, mtp)
    state = facts.get("ssm_state_size") or 0
    inner = facts.get("ssm_inner_size") or 0
    if not (state and inner and n_rec):
        return 0
    return n_rec * state * inner * 4 * _resolve_slots(config)


def _compute_buffers_bytes(facts: dict[str, Any], config: dict[str, Any]) -> int:
    """ggml scheduler compute-buffer reserve. Approximation: a calibrated floor
    plus the f16 pp-graph attention mask (``n_ctx x n_ubatch`` cells) scaled by
    the sequence count. The real reserve depends on graph shape and is not a
    closed form; the runner still catches actual OOM at launch."""
    n_ctx = config.get("n_ctx") or max(config.get("depths") or [BENCH_MAX_DEPTH])
    n_ubatch = config.get("n_ubatch") or 512
    mask_bytes = n_ctx * n_ubatch * COMPUTE_MASK_BYTES_PER_CELL
    return int(COMPUTE_BASE_MB * MIB) + mask_bytes * _resolve_slots(config)


def estimate_placement(facts: dict[str, Any], tensors: list[dict[str, Any]],
                       config: dict[str, Any], *,
                       sidecars: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """One candidate config -> ``{vram_peak_mb, ram_peak_mb, components}``.

    ``components`` breaks each peak into named MiB parts (vram/ram dicts);
    peaks are exact byte sums divided by MiB, rounded to 2 decimals."""
    n_layer = facts.get("n_layer") or 0
    layers = resolve_layers(config, n_layer)
    cpu_moe = max(0, int(config.get("n_cpu_moe") or 0))
    cache_mib = config.get("moe_cache_mib") or 0
    cache_bytes = int(cache_mib) * MIB
    spec_type = config.get("spec_type")

    expert, nonexpert, base = split_layer_bytes(tensors, n_layer)

    # MTP/nextn blocks are not loaded without spec decoding.
    mtp = set() if spec_type else _mtp_blocks(tensors)
    eff_expert = [expert[i] if i not in mtp else 0 for i in range(n_layer)]
    eff_nonexpert = [nonexpert[i] if i not in mtp else 0 for i in range(n_layer)]

    # token_embd stays on host RAM; the rest of the base offloads with output.
    token_embd = _token_embd_bytes(tensors)
    other_base = base - token_embd

    vram: dict[str, int] = {}
    ram: dict[str, int] = {}

    cpu_expert_bytes = sum(eff_expert[i] for i in range(min(cpu_moe, n_layer)))
    gpu_expert_bytes = sum(eff_expert[i] for i in range(cpu_moe, n_layer))

    if layers >= 1:
        vram["weights_nonexpert"] = sum(eff_nonexpert) + other_base
        vram["weights_experts"] = gpu_expert_bytes
    else:
        ram["weights_nonexpert"] = sum(eff_nonexpert) + other_base
        ram["weights_experts"] = sum(eff_expert)
    if token_embd:
        ram["weights_token_embd"] = token_embd

    # Expert pool host-resident when i < n_cpu_moe.
    if cpu_expert_bytes:
        ram["weights_experts"] = cpu_expert_bytes

    # MoE cache: a VRAM cache for experts ALREADY host-resident, so it ADDS
    # min(cache, host expert bytes) to VRAM and leaves the host experts in RAM.
    if cache_bytes > 0 and cpu_expert_bytes > 0:
        vram["moe_cache"] = min(cache_bytes, cpu_expert_bytes)

    # KV cache (+ lightning indexer K): nkvo -> RAM, else VRAM (SPEC §5.3).
    kv = kv_bytes(facts, config, tensors)
    if config.get("nkvo"):
        if kv:
            ram["kv_cache"] = kv
    elif kv:
        vram["kv_cache"] = kv

    # Recurrent (SSM) state, scaled by parallel sequences.
    rs = _recurrent_state_bytes(facts, config, tensors)
    if rs:
        vram["recurrent_state"] = rs

    # mmproj: only when the config sets it; offload decides VRAM vs RAM.
    mmproj = _mmproj_bytes(config, sidecars or [])
    if mmproj:
        if _offload_mmproj(config):
            vram["mmproj"] = mmproj
        else:
            ram["mmproj"] = mmproj

    vram["compute_buffers"] = _compute_buffers_bytes(facts, config)
    vram["vram_overhead"] = int(VRAM_OVERHEAD_MB * MIB)
    ram["process_overhead"] = int(PROCESS_OVERHEAD_MB * MIB)

    vram_total = sum(vram.values())
    ram_total = sum(ram.values())
    return {
        "vram_peak_mb": round(_mib(vram_total), 2),
        "ram_peak_mb": round(_mib(ram_total), 2),
        "components": {
            "vram": {name: round(_mib(value), 2) for name, value in vram.items()},
            "ram": {name: round(_mib(value), 2) for name, value in ram.items()},
        },
    }


def read_model_header(model_row: dict[str, Any]) -> tuple[dict[str, Any] | None,
                                                           dict[str, Any] | None]:
    """(concatenated tensor list, facts) from every shard path; (None, None)
    when unreadable. Header-only reads, never tensor data (SPEC §5.3)."""
    infos: list[dict[str, Any]] = []
    for shard in model_row.get("shard_paths") or []:
        try:
            infos.append(read_gguf(shard))
        except (GGUFError, OSError):
            return None, None
    if not infos:
        return None, None
    tensors = [t for info in infos for t in info["tensors"]]
    return tensors, extract_facts(infos[0])


def estimate_for_model(model_row: dict[str, Any], config: dict[str, Any]
                       ) -> dict[str, Any] | None:
    """Estimate one config for a model row; None when the header is unreadable
    or the model has no shards (the budget rule then skips, documented)."""
    tensors, facts = read_model_header(model_row)
    if tensors is None or facts is None:
        return None
    return estimate_placement(facts, tensors, config,
                              sidecars=model_row.get("sidecar_files") or [])


def read_memtotal_mb(proc_root: str | Path = "/proc") -> int | None:
    """MemTotal in MiB from ``{proc_root}/meminfo`` when present, else
    /proc/meminfo (hermetic for tests; None when unreadable)."""
    path = Path(proc_root) / "meminfo"
    if not path.is_file():
        path = Path("/proc/meminfo")
    try:
        mem = parse_meminfo(path.read_text(encoding="utf-8"))
    except OSError:
        return None
    total_kb = mem.get("MemTotal")
    return total_kb // 1024 if total_kb else None


def resolve_budgets(config: Config, device_entry: dict[str, Any] | None,
                    proc_root: str | Path = "/proc") -> dict[str, Any] | None:
    """``{vram_budget_mb, ram_budget_mb}`` (SPEC §5.7): device vram minus
    ``vram_reserve_mb``, MemTotal minus ``ram_reserve_mb``. None when either
    source is unavailable (the budget rule skips, documented)."""
    memtotal_mb = read_memtotal_mb(proc_root)
    vram_mb = device_entry.get("vram_mb") if device_entry else None
    if memtotal_mb is None or vram_mb is None:
        return None
    return {
        "vram_budget_mb": int(vram_mb) - config.vram_reserve_mb,
        "ram_budget_mb": int(memtotal_mb) - config.ram_reserve_mb,
    }