"""llama.cpp adapter (SPEC §5.2): canonical config -> per-tool command lines.

Single module for all flag spellings, value types and defaults. Spellings come
from :data:`lbl.core.capability.CANONICAL_FLAGS` (the same table the
per-build capability inventory is parsed from), verified against the captured
b13385/v13180 help fixtures; ``--repack`` on bench is ``--repack <0|1>`` while
on the server it is the ``--repack/--no-repack`` flagpair, and bench has no
``-c``/``-tb`` (SPEC 5.2 table). Values are tri-state/enum strings, never bools
except the flagpair keys (jinja/cache_prompt/cache_idle_slots/cont_batching/
repack), which use each tool's own negation spelling.

Runner-owned flags (SPEC §5.2): the server command carries ``--host``/``--port``
(random free localhost port) and ``--metrics``; ``--props`` stays off (POST
/props mutates global state) and ``--slots`` is left at its default (on), so
neither is passed. The same builder feeds the M4 export; M2 delivers
build-and-run only.

Gating (plan-m2 deliverable 3): a canonical key whose capability is absent for
EVERY tool of the build fails ``unsupported_config`` before queueing. Keys the
running tool does not accept are recorded as ``dropped_for_tool`` (n_ctx for
bench — never passed, per SPEC 5.7) instead of failing.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
from pathlib import Path
from typing import Any, Iterable

from .core import hostos
from .core.capability import CANONICAL_FLAGS, TOOLS
from .pins import BENCH_DEPTHS, N_GEN, N_PROMPT, REPETITIONS

# Canonical keys -> tools that accept them as a flag (SPEC 5.2 table). A key
# absent for a tool is dropped_for_tool, never passed with a guessed spelling.
ACCEPTS: dict[str, tuple[str, ...]] = {
    "device": TOOLS,
    "split_mode": TOOLS,
    "tensor_split": TOOLS,
    "n_ctx": ("llama-server", "llama-perplexity"),  # bench sizes ctx from -d/-p/-n
    "n_batch": TOOLS,
    "n_ubatch": TOOLS,
    "flash_attn": TOOLS,
    "load_mode": TOOLS,
    "lazy_mode": ("llama-bench",),
    "repack": TOOLS,
    "type_k": TOOLS,
    "type_v": TOOLS,
    "n_gpu_layers": TOOLS,
    "n_cpu_moe": TOOLS,
    "moe_cache_mib": ("llama-server",),
    "moe_cache_cpu_share": ("llama-server",),
    "threads": TOOLS,
    "threads_batch": ("llama-server", "llama-perplexity"),
    "parallel": ("llama-server",),
    "cont_batching": ("llama-server",),
    "cache_prompt": ("llama-server",),
    "cache_idle_slots": ("llama-server",),
    "kv_unified_per_slot": ("llama-server",),
    "fit": ("llama-server", "llama-perplexity"),  # bench expresses fit via -fitt only
    "fit_target": TOOLS,
    "fit_ctx": TOOLS,
    "jinja": ("llama-server",),
    "chat_template_file": ("llama-server",),
    "chat_template_kwargs": ("llama-server",),
    "reasoning": ("llama-server",),
    "reasoning_effort": ("llama-server",),
    "reasoning_budget": ("llama-server",),
    "reasoning_format": ("llama-server",),
    "spec_type": ("llama-server",),
    "spec_draft_n_max": ("llama-server",),
    "spec_draft_p_min": ("llama-server",),
    "spec_draft_model": ("llama-server",),
    "spec_draft_type_k": ("llama-server",),
    "spec_draft_type_v": ("llama-server",),
    "spec_draft_n_cpu_moe": ("llama-server",),
    "extra_shards": ("llama-server",),
    "mmproj": ("llama-server",),
    "image_min_tokens": ("llama-server",),
    "rope_scaling": ("llama-server", "llama-perplexity"),
    "rope_scale": ("llama-server", "llama-perplexity"),
    "rope_freq_base": ("llama-server", "llama-perplexity"),
    "rope_freq_scale": ("llama-server", "llama-perplexity"),
    "yarn_orig_ctx": ("llama-server", "llama-perplexity"),
    "yarn_ext_factor": ("llama-server", "llama-perplexity"),
    "yarn_attn_factor": ("llama-server", "llama-perplexity"),
    "yarn_beta_slow": ("llama-server", "llama-perplexity"),
    "yarn_beta_fast": ("llama-server", "llama-perplexity"),
    "extra_args": TOOLS,
}

# Runner-owned: never experiment space, never gated, never taken from config.
RUNNER_OWNED = frozenset({"metrics", "props", "slots"})

# Config keys the runner reads but that are not canonical flags: bench-stage
# parameters per SPEC §5.7, the M2 module dispatch, and the M4 placement
# estimator's ``mmproj_offload`` input — skipped by gating and by the command
# builder. ``nkvo`` is placement-only: placement.py decides KV -> RAM (vs VRAM)
# from it; the adapter passes it via an explicit clause (_format_nkvo, wired in
# the dispatch below) using the verified help spellings (server flagpair
# -nkvo/-kvo, bench -nkvo <0|1>).
NON_FLAG_KEYS = frozenset({"modules", "allow_igpu", "depths", "n_prompt", "n_gen",
                           "repetitions", "nkvo", "mmproj_offload"})

# Flagpair/bool keys: off spelling per tool (verified in the b13385 help).
NEGATIONS: dict[str, dict[str, str]] = {
    "jinja": {"llama-server": "--no-jinja"},
    "cache_prompt": {"llama-server": "--no-cache-prompt"},
    "cache_idle_slots": {"llama-server": "--no-cache-idle-slots"},
    "cont_batching": {"llama-server": "--no-cont-batching"},
    "repack": {"llama-server": "--no-repack"},
}

# Per-tool value styles for the two keys that differ between tools.
# repack: server flagpair (--repack / --no-repack); bench takes --repack <0|1>.
# llama-perplexity repack spelling is unverified (Phase-2 tool, never run in M2).
_VALUE_STYLE: dict[str, dict[str, str]] = {
    "repack": {"llama-server": "flagpair", "llama-bench": "01", "llama-perplexity": "01"},
}

TRUTHY = ("on", "true", "1", 1, True)

# llama-bench's -ngl takes an integer only (bench help: default -1); "all" and
# "auto" are rejected as "invalid parameter for argument: -ngl". In llama.cpp
# -1 means all layers (src/llama-model.cpp: params.n_gpu_layers >= 0 ?
# params.n_gpu_layers : hparams.n_layer_all + 1). The server accepts
# auto|all|N verbatim (server help), so only bench is normalized.
_BENCH_NGL_VALUES = {"all": "-1", "auto": "-1"}


def _is_on(value: Any) -> bool:
    return value in TRUTHY


def _csv(values: Iterable[Any]) -> str:
    return ",".join(str(v) for v in values)


def _bench_ngl(value: Any) -> Any:
    """Map bench's -ngl aliases to the integer -1 (single value or batch list)."""
    if isinstance(value, (list, tuple)):
        return [_bench_ngl(item) for item in value]
    if isinstance(value, str):
        return _BENCH_NGL_VALUES.get(value, value)
    return value


def _format_flag(key: str, tool: str, value: Any) -> list[str]:
    """One canonical key + value -> argv fragment for one tool."""
    spellings = CANONICAL_FLAGS.get(key, {}).get(tool) or []
    if not spellings:
        return []  # tool does not carry this key (caller records the drop)
    flag = spellings[0]
    negation = NEGATIONS.get(key, {}).get(tool)
    style = _VALUE_STYLE.get(key, {}).get(tool)
    if style == "flagpair" or negation:
        return [flag] if _is_on(value) else ([negation] if negation else [flag])
    if style == "01":
        return [flag, "1" if _is_on(value) else "0"]
    if key == "n_gpu_layers" and tool == "llama-bench":
        value = _bench_ngl(value)
    if isinstance(value, (list, tuple)):
        return [flag, _csv(value)]
    return [flag, str(value)]


def format_setting(key: str, tool: str, value: Any) -> list[str]:
    """Public one-key formatter: canonical key + value -> argv fragment.

    Wrapper over :func:`_format_flag` so the llama-swap reader (services) can
    render single settings without touching flag spellings outside this module
    (SPEC §5.2: all spellings live here)."""
    return _format_flag(key, tool, value)


def dropped_for_tool(tool: str, config: dict[str, Any]) -> list[str]:
    """Canonical config keys the tool does not accept (recorded, never passed).

    bench drops ``n_ctx`` (SPEC 5.2/5.7: context is sized from -d/-p/-n) and
    ``fit`` (bench has -fitt only; M4 owns fit semantics)."""
    return sorted(
        key for key, value in config.items()
        if value is not None and key in ACCEPTS and key not in RUNNER_OWNED
        and tool not in ACCEPTS[key]
    )


def unsupported_config_keys(config: dict[str, Any], capabilities: dict[str, Any]) -> list[str]:
    """Build-level capability gating (SPEC §5.2, plan-m2 deliverable 3).

    A canonical config key fails ``unsupported_config`` when the build lacks
    its capability for EVERY tool (absent on the whole build). Keys present on
    at least one tool pass here and are dropped per running tool by
    :func:`dropped_for_tool`. Accepts both the builds-table shape
    (``{tool: {key: bool}}``) and the fixture shape (``{tools: {...}}``)."""
    per_tool = capabilities.get("tools", capabilities) if isinstance(capabilities, dict) else {}
    out: list[str] = []
    for key, value in config.items():
        if value is None or key in RUNNER_OWNED or key in NON_FLAG_KEYS or key not in ACCEPTS:
            continue
        present = any(
            bool(per_tool.get(tool, {}).get(key, False)) for tool in TOOLS
        )
        if not present:
            out.append(key)
    return sorted(out)


class ExtraArgsCollision(ValueError):
    """extra_args carries a token that collides with a canonical flag (SPEC §5.2)."""


def check_extra_args(tool: str, extra_args: Iterable[str]) -> None:
    """Reject extra args that collide with a canonical flag spelling for the tool."""
    canonical: set[str] = set()
    for per_tool in CANONICAL_FLAGS.values():
        canonical.update(per_tool.get(tool, []))
    for token in extra_args:
        token = str(token)
        for flag in canonical:
            if token == flag or token.startswith(flag + "="):
                raise ExtraArgsCollision(
                    f"extra_args token {token!r} collides with canonical flag {flag!r} ({tool})"
                )


def _format_nkvo(tool: str, value: Any) -> list[str]:
    """nkvo boolean -> tool flag (verified help fixtures, build 13385):
    server ``-nkvo`` / ``-kvo`` flagpair; bench ``-nkvo <0|1>``."""
    if tool == "llama-server":
        return ["-nkvo"] if _is_on(value) else ["-kvo"]
    if tool == "llama-bench":
        return ["-nkvo", "1" if _is_on(value) else "0"]
    return []


def main_model_path(model: dict[str, Any] | None) -> str | None:
    """Main shard file for the ``-m`` flag (llama.cpp opens files, not dirs).

    Split models load their remaining shards by naming convention from
    ``shard_paths[0]``; single-file models also record their .gguf there
    (services/models.py scan_model_dir). Falls back to the model row ``path``
    when no shards are recorded."""
    if not model:
        return None
    shards = model.get("shard_paths") or []
    if shards:
        return str(shards[0])
    path = model.get("path")
    return str(path) if path is not None else None


def build_command(tool: str, config: dict[str, Any], *, binary: str | Path,
                  model_path: str | Path | None = None,
                  runner_flags: Iterable[str] = (),
                  pre_flags: Iterable[str] = ()) -> tuple[list[str], list[str]]:
    """Canonical config -> argv for one tool. Returns (argv, dropped_keys).

    ``pre_flags`` are inserted right after the binary (bench output/depth/pp/tg
    params); ``runner_flags`` carries the runner-owned server flags
    (--host/--port/--metrics) and are never taken from the config. Model path is
    passed as ``-m`` for both bench and server (b13385 help: ``-m, --model FNAME``)."""
    argv: list[str] = [str(binary)]
    argv += [str(flag) for flag in pre_flags]
    if model_path is not None:
        argv += ["-m", str(model_path)]
    dropped: list[str] = []
    for key, value in config.items():
        if value is None or key in RUNNER_OWNED:
            continue
        if key == "extra_args":
            check_extra_args(tool, value)
            argv += [str(item) for item in value]
            continue
        if key == "nkvo":
            argv += _format_nkvo(tool, value)
            continue
        if key in NON_FLAG_KEYS or key not in ACCEPTS:
            continue
        if tool not in ACCEPTS[key] or not CANONICAL_FLAGS.get(key, {}).get(tool):
            dropped.append(key)
            continue
        argv += _format_flag(key, tool, value)
    argv += [str(flag) for flag in runner_flags]
    return argv, sorted(dropped)


def build_bench_command(config: dict[str, Any], build: dict[str, Any], *,
                        model_path: str | Path | None = None,
                        depths: Iterable[int] = BENCH_DEPTHS,
                        n_prompt: int = N_PROMPT, n_gen: int = N_GEN,
                        repetitions: int = REPETITIONS) -> tuple[list[str], list[str]]:
    """llama-bench argv: SPEC §5.7 defaults (depths -d, pp -p, tg -n, reps -r)
    and ``-o jsonl``. ``n_ctx`` is never passed (dropped_for_tool)."""
    return build_command(
        "llama-bench", config, binary=build["bench_path"], model_path=model_path,
        pre_flags=["-o", "jsonl", "-d", _csv(depths), "-p", str(n_prompt),
                   "-n", str(n_gen), "-r", str(repetitions)],
    )


def build_server_command(config: dict[str, Any], build: dict[str, Any], *,
                         model_path: str | Path | None = None,
                         host: str = "127.0.0.1", port: int = 0) -> tuple[list[str], list[str]]:
    """llama-server argv with the runner-owned flags: random free port is the
    caller's job (``port``); ``--props`` stays off and ``--slots`` is left at
    its default (on), so neither is passed (SPEC §5.2)."""
    return build_command(
        "llama-server", config, binary=build["server_path"], model_path=model_path,
        runner_flags=["--host", host, "--port", str(port), "--metrics"],
    )


def shell_command(argv: Iterable[str]) -> str:
    """Shell-quoted one-liner for command_lines and the M4 export."""
    return hostos.join_command(str(part) for part in argv)


# ------------------------------------------------------------------ environment

# Env snapshot allowlist (SPEC §5.4 step 2): never dump os.environ.
ENV_ALLOW_PREFIXES = ("HSA_", "HIP_", "GGML_", "LLAMA_ARG_")


def capture_env(environ: dict[str, str] | None = None, *, lib_dir: str | Path,
                chat_template_file: str | Path | None = None) -> dict[str, Any]:
    """Recorded env snapshot: the LD_LIBRARY_PATH used (none on
    Windows), allowlisted runtime vars
    and the chat-template hash. PATH is deliberately absent (exec-only need)."""
    environ = os.environ if environ is None else environ
    snapshot: dict[str, Any] = dict(hostos.library_env(lib_dir))
    for key in sorted(environ):
        if key.startswith(ENV_ALLOW_PREFIXES):
            snapshot[key] = environ[key]
    if chat_template_file:
        path = Path(chat_template_file)
        try:
            snapshot["chat_template_hash"] = (
                "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            )
        except OSError:
            snapshot["chat_template_hash"] = None  # recorded, not fatal
    return snapshot


def exec_env(environ: dict[str, str] | None = None, *, lib_dir: str | Path) -> dict[str, str]:
    """Environment a child is launched with: allowlist + the LD_LIBRARY_PATH the
    build requires + PATH (subprocess shebangs need it; it is not snapshotted)."""
    environ = os.environ if environ is None else environ
    env = hostos.library_env(lib_dir)
    if hostos.IS_WINDOWS:
        env.update({key: environ[key] for key in hostos.WINDOWS_ENV if key in environ})
    if "PATH" in environ:
        env["PATH"] = environ["PATH"]
    for key, value in environ.items():
        if key.startswith(ENV_ALLOW_PREFIXES):
            env[key] = value
    return env


# ------------------------------------------------------------------ hashing

def config_hash(*, model_id: int | None, model_sha256: str | None, build_id: int | None,
                config: dict[str, Any], modules: Iterable[str] = ()) -> str:
    """Canonical config hash (SPEC §4, defined in this one function): canonical
    JSON of model/build identity + explicit-null config + resolved modules."""
    payload = json.dumps(
        {
            "model_id": model_id,
            "model_sha256": model_sha256,
            "build_id": build_id,
            "config": config,
            "modules": sorted(modules),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ bench JSONL

# Row field -> canonical config key. n_depth/n_prompt/n_gen are per-test axes,
# not config attribution fields (SPEC §5.4 step 3: match by config fields).
_ROW_ATTRIBUTION: dict[str, str] = {
    "n_gpu_layers": "n_gpu_layers",
    "n_cpu_moe": "n_cpu_moe",
    "n_batch": "n_batch",
    "n_ubatch": "n_ubatch",
    "n_threads": "threads",
    "type_k": "type_k",
    "type_v": "type_v",
    "split_mode": "split_mode",
    "flash_attn": "flash_attn",
    "load_mode": "load_mode",
    "lazy_mode": "lazy_mode",
    "repack": "repack",
    "devices": "device",
    "tensor_split": "tensor_split",
    "fit_target": "fit_target",
}


def normalize_value(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return _csv(value)
    return str(value)


def parse_bench_row(line: str) -> dict[str, Any] | None:
    """One JSONL line -> row dict; None when malformed (tolerant parser, plan-m2 P4)."""
    line = line.strip()
    if not line:
        return None
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    return row if isinstance(row, dict) else None


def _attribution_value(key: str, value: Any) -> str:
    if key == "n_gpu_layers":
        value = _bench_ngl(value)
    return normalize_value(value)


def row_matches_config(row: dict[str, Any], config: dict[str, Any]) -> bool:
    """Attribution by config fields, not order (SPEC §5.4 step 3). Only fields
    present in BOTH row and config are compared; missing row fields tolerate
    missing config values and vice versa (drift-tolerant, plan-m2 P4)."""
    for field, key in _ROW_ATTRIBUTION.items():
        if field not in row or key not in config or config[key] is None:
            continue
        if (_attribution_value(key, row[field])
                != _attribution_value(key, config[key])):
            return False
    return True


def rows_to_measurements(rows: list[dict[str, Any]], *, module: str = "throughput",
                         tags: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Bench rows -> measurement rows. pp tests have n_prompt>0/n_gen==0, tg
    tests n_prompt==0/n_gen>0; raw ``samples_ts`` arrays are stored with
    ``samples_source='raw'`` (SPEC §5.4 step 3). Missing raw samples fall back
    to the single ``avg_ts`` value so a drifted row still yields a measurement."""
    out: list[dict[str, Any]] = []
    for row in rows:
        n_prompt = row.get("n_prompt") or 0
        n_gen = row.get("n_gen") or 0
        if n_prompt > 0 and n_gen == 0:
            metric = "pp_tps"
        elif n_prompt == 0 and n_gen > 0:
            metric = "tg_tps"
        else:
            continue  # mixed/absent test shape: not a pp or tg measurement
        samples = [float(s) for s in (row.get("samples_ts") or [])
                   if isinstance(s, (int, float)) and not isinstance(s, bool)]
        if not samples and row.get("avg_ts") is not None:
            samples = [float(row["avg_ts"])]
        if not samples:
            continue
        out.append({
            "module": module,
            "metric": metric,
            "context_depth": int(row.get("n_depth") or 0),
            "concurrency": None,
            "unit": "tok/s",
            "samples": samples,
            "samples_source": "raw",
            "n": len(samples),
            "mean": statistics.fmean(samples),
            "median": statistics.median(samples),
            "stddev": statistics.stdev(samples) if len(samples) > 1 else 0.0,
            "min": min(samples),
            "max": max(samples),
            "tags": tags or {},
        })
    return out
