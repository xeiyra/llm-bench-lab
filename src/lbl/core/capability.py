"""Build capability inventory: parse ``--version``/``--help``/``--list-devices``
per llama.cpp build (SPEC §2.4 placement; moved from scripts/compat.py in M1).

Runs ONLY the allowed read-only invocations (SPEC 0.4): no model is ever
loaded. Stdlib only, so the compat CLI stays runnable with plain ``python3``.

Text parsers keep the M0 contracts byte-for-byte (the captured fixtures are
regenerated from these functions):
``parse_version`` is stderr-aware and exit-1-tolerant (old builds print help
and exit 1 instead of a version line), ``parse_devices`` covers descriptions
containing parentheses, and ``flag_present`` uses word-boundary matching so
``-fitt`` never lights up ``-fit``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from . import hostos

TIMEOUT_S = 30

TOOLS = ("llama-server", "llama-bench", "llama-perplexity")

# key -> (tool, args, fixture filename)
INVOCATIONS = {
    "version": ("llama-bench", ["--version"], "version.txt"),
    "server_help": ("llama-server", ["--help"], "server-help.txt"),
    "bench_help": ("llama-bench", ["--help"], "bench-help.txt"),
    "ppl_help": ("llama-perplexity", ["--help"], "ppl-help.txt"),
    "list_devices": ("llama-bench", ["--list-devices"], "list-devices.txt"),
}

VERSION_RE = re.compile(r"version:\s*(\S+)\s*\(build\s+(\d+),\s*commit\s+([0-9a-fA-F]{7,40})\)")
DEVICE_RE = re.compile(r"^\s*(\w+):\s*(.+?)\s*\((\d+) MiB,\s*(\d+) MiB free\)\s*$")
# "ggml_vulkan: 0 = ... | uma: 1 | ..." — the iGPU signal for Vulkan devices (plan-m1 P4).
VULKAN_UMA_RE = re.compile(r"ggml_vulkan:\s*(\d+)\s*=.*\|\s*uma:\s*([01])\b")

# Canonical config key (SPEC 5.2) -> tool -> flag spellings to look for in --help.
# Presence = any spelling matches as a standalone token (word-boundary regex).
# bench has no -c (n_ctx not accepted) and no -tb; bench "fit" is -fitt only.
CANONICAL_FLAGS: dict[str, dict[str, list[str]]] = {
    "device": {t: ["-dev", "--device"] for t in TOOLS},
    "split_mode": {t: ["-sm", "--split-mode"] for t in TOOLS},
    "tensor_split": {t: ["-ts", "--tensor-split"] for t in TOOLS},
    "n_ctx": {t: ["-c", "--ctx-size"] for t in TOOLS},
    "n_batch": {t: ["-b", "--batch-size"] for t in TOOLS},
    "n_ubatch": {t: ["-ub", "--ubatch-size"] for t in TOOLS},
    "flash_attn": {t: ["-fa", "--flash-attn"] for t in TOOLS},
    "load_mode": {t: ["-lm", "--load-mode"] for t in TOOLS},
    "lazy_mode": {"llama-bench": ["-lzm", "--lazy-mode"]},
    "repack": {t: ["--repack"] for t in TOOLS},
    "type_k": {t: ["-ctk", "--cache-type-k"] for t in TOOLS},
    "type_v": {t: ["-ctv", "--cache-type-v"] for t in TOOLS},
    "n_gpu_layers": {t: ["-ngl", "--gpu-layers", "--n-gpu-layers"] for t in TOOLS},
    "n_cpu_moe": {t: ["--n-cpu-moe", "-ncmoe"] for t in TOOLS},
    "moe_cache_mib": {"llama-server": ["--moe-cache-mib"]},
    "moe_cache_cpu_share": {"llama-server": ["--moe-cache-cpu-share"]},
    "threads": {t: ["-t", "--threads"] for t in TOOLS},
    "threads_batch": {"llama-server": ["-tb", "--threads-batch"], "llama-perplexity": ["-tb", "--threads-batch"]},
    "parallel": {"llama-server": ["-np", "--parallel"]},
    "cont_batching": {"llama-server": ["-cb", "--cont-batching"]},
    "cache_prompt": {"llama-server": ["--cache-prompt"]},
    "cache_idle_slots": {"llama-server": ["--cache-idle-slots"]},
    "kv_unified_per_slot": {"llama-server": ["--kv-unified-per-slot"]},
    "fit": {
        "llama-server": ["-fit", "--fit"],
        "llama-perplexity": ["-fit", "--fit"],
        "llama-bench": ["-fitt"],  # bench only has -fitt (= fit on with margin)
    },
    "fit_target": {t: ["-fitt", "--fit-target"] for t in TOOLS},
    "fit_ctx": {t: ["-fitc", "--fit-ctx"] for t in TOOLS},
    "jinja": {"llama-server": ["--jinja"]},
    "chat_template_file": {"llama-server": ["--chat-template-file"]},
    "chat_template_kwargs": {"llama-server": ["--chat-template-kwargs"]},
    "reasoning": {"llama-server": ["-rea", "--reasoning"]},
    "reasoning_effort": {"llama-server": ["--reasoning-effort"]},
    "reasoning_budget": {"llama-server": ["--reasoning-budget"]},
    "reasoning_format": {"llama-server": ["--reasoning-format"]},
    "spec_type": {"llama-server": ["--spec-type"]},
    "spec_draft_n_max": {"llama-server": ["--spec-draft-n-max"]},
    "spec_draft_p_min": {"llama-server": ["--spec-draft-p-min", "--draft-p-min"]},
    "spec_draft_model": {"llama-server": ["--spec-draft-model"]},
    "spec_draft_type_k": {"llama-server": ["-ctkd", "--cache-type-k-draft"]},
    "spec_draft_type_v": {"llama-server": ["-ctvd", "--cache-type-v-draft"]},
    "spec_draft_n_cpu_moe": {"llama-server": ["-ncmoed", "--n-cpu-moe-draft", "--spec-draft-ncmoe"]},
    "extra_shards": {"llama-server": ["--ple", "--shard"]},
    "mmproj": {"llama-server": ["--mmproj", "-mm"]},
    "image_min_tokens": {"llama-server": ["--image-min-tokens"]},
    "rope_scaling": {"llama-server": ["--rope-scaling"], "llama-perplexity": ["--rope-scaling"]},
    "rope_scale": {"llama-server": ["--rope-scale"], "llama-perplexity": ["--rope-scale"]},
    "rope_freq_base": {"llama-server": ["--rope-freq-base"], "llama-perplexity": ["--rope-freq-base"]},
    "rope_freq_scale": {"llama-server": ["--rope-freq-scale"], "llama-perplexity": ["--rope-freq-scale"]},
    "yarn_orig_ctx": {"llama-server": ["--yarn-orig-ctx"], "llama-perplexity": ["--yarn-orig-ctx"]},
    "yarn_ext_factor": {"llama-server": ["--yarn-ext-factor"], "llama-perplexity": ["--yarn-ext-factor"]},
    "yarn_attn_factor": {"llama-server": ["--yarn-attn-factor"], "llama-perplexity": ["--yarn-attn-factor"]},
    "yarn_beta_slow": {"llama-server": ["--yarn-beta-slow"], "llama-perplexity": ["--yarn-beta-slow"]},
    "yarn_beta_fast": {"llama-server": ["--yarn-beta-fast"], "llama-perplexity": ["--yarn-beta-fast"]},
    "metrics": {"llama-server": ["--metrics"]},
    "props": {"llama-server": ["--props"]},
    "slots": {"llama-server": ["--slots"]},
}

# Source/script dirs never treated as build roots (plan-m1 decision).
SKIP_DIRS = frozenset({"llama.cpp", "llama-swap", "bench-results", "trash"})


def detect_layout(root: Path) -> tuple[str, Path, Path] | None:
    """Return (layout, bin_dir, lib_dir) for 'bin' or 'flat', else None."""
    bin_dir = root / "bin"
    server = hostos.program_file("llama-server")
    if (bin_dir / server).is_file():
        return "bin", bin_dir, bin_dir
    # Where Visual Studio puts what it builds.
    if hostos.IS_WINDOWS and (bin_dir / "Release" / server).is_file():
        return "bin", bin_dir / "Release", bin_dir / "Release"
    if (root / server).is_file():
        return "flat", root, root
    return None


def run_invocation(bin_dir: Path, lib_dir: Path, tool: str, args: list[str]) -> dict:
    """Run one allowed invocation; never raises, records failures gracefully."""
    path = bin_dir / hostos.program_file(tool)
    record = {"tool": tool, "args": args, "exit_code": None, "ok": False, "note": None,
              "stdout": "", "stderr": ""}
    if not path.is_file():
        record["note"] = "binary missing"
        return record
    env = os.environ.copy()
    env.update(hostos.library_env(lib_dir))
    try:
        proc = subprocess.run(
            [str(path), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT_S,
            env=env,
            cwd=str(bin_dir),
        )
    except subprocess.TimeoutExpired as exc:
        record["note"] = f"timeout after {TIMEOUT_S}s"
        record["stdout"] = exc.stdout if isinstance(exc.stdout, str) else ""
        record["stderr"] = exc.stderr if isinstance(exc.stderr, str) else ""
        return record
    except OSError as exc:
        record["note"] = f"exec failed: {exc}"
        return record
    record["exit_code"] = proc.returncode
    record["ok"] = proc.returncode == 0
    record["stdout"] = proc.stdout
    record["stderr"] = proc.stderr
    return record


def combined(record: dict) -> str:
    """stdout followed by stderr — what a ``2>&1`` capture would show."""
    parts = [record["stdout"], record["stderr"]]
    return "\n".join(p for p in parts if p)


def parse_version(text: str) -> dict | None:
    match = VERSION_RE.search(text)
    if not match:
        return None
    return {"version": match.group(1), "build": int(match.group(2)), "commit": match.group(3)}


def parse_devices(text: str) -> list[dict]:
    devices = []
    for line in text.splitlines():
        match = DEVICE_RE.match(line)
        if match:
            devices.append({
                "device": match.group(1),
                "description": match.group(2),
                "vram_mb": int(match.group(3)),
                "free_mb": int(match.group(4)),
            })
    return devices


def first_gpu(devices: list[dict]) -> str | None:
    """The first device that is a graphics card: not an iGPU, and not an entry
    without memory of its own (BLAS reports 0 MiB). None when there is none."""
    return next((d.get("device") for d in devices
                 if not d.get("is_igpu") and d.get("vram_mb") != 0), None)


def parse_vulkan_uma_flags(text: str) -> dict[str, bool]:
    """``ggml_vulkan: N = ... | uma: 1`` lines -> {"VulkanN": True/False}.

    ``uma: 1`` marks a device sharing system memory (iGPU, plan-m1 P4)."""
    flags: dict[str, bool] = {}
    for line in text.splitlines():
        match = VULKAN_UMA_RE.search(line)
        if match:
            flags[f"Vulkan{match.group(1)}"] = match.group(2) == "1"
    return flags


def flag_present(flag: str, text: str) -> bool:
    return re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", text) is not None


def detect_capabilities(help_texts: dict[str, str]) -> dict[str, dict[str, bool]]:
    """canonical key -> tool -> flag present (all tools x all keys; False = absent)."""
    capabilities: dict[str, dict[str, bool]] = {}
    for tool in TOOLS:
        text = help_texts.get(tool, "")
        capabilities[tool] = {}
        for key, per_tool in CANONICAL_FLAGS.items():
            flags = per_tool.get(tool, [])
            capabilities[tool][key] = any(flag_present(flag, text) for flag in flags)
    return capabilities


def capability_hash(capabilities: dict) -> str:
    payload = json.dumps(capabilities, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def scan_build(root: Path) -> dict:
    label = root.name
    layout = detect_layout(root)
    meta: dict = {
        "label": label,
        "root_dir": str(root),
        "layout": layout[0] if layout else None,
        "bin_dir": str(layout[1]) if layout else None,
        "lib_dir": str(layout[2]) if layout else None,
        "tools": {},
        "invocations": {},
        "version": None,
        "devices": [],
        "capability_hash": None,
        "capabilities": None,
    }
    if layout is None:
        meta["note"] = "unrecognized layout: no bin/llama-server and no llama-server in root"
        return meta

    bin_dir, lib_dir = layout[1], layout[2]
    meta["tools"] = {tool: str(bin_dir / hostos.program_file(tool)) for tool in TOOLS}
    help_texts: dict[str, str] = {}
    for key, (tool, args, _filename) in INVOCATIONS.items():
        record = run_invocation(bin_dir, lib_dir, tool, args)
        meta["invocations"][key] = {
            "tool": tool,
            "args": args,
            "exit_code": record["exit_code"],
            "ok": record["ok"],
            "note": record["note"],
            "stdout_bytes": len(record["stdout"]),
            "stderr_bytes": len(record["stderr"]),
        }
        meta.setdefault("_captures", {})[key] = combined(record)
        if key.endswith("_help") and record["stdout"]:
            help_texts[tool] = record["stdout"]

    version_record = meta["invocations"]["version"]
    version_text = meta["_captures"]["version"]
    parsed = parse_version(version_text)
    meta["version"] = parsed
    if parsed is None:
        meta["version_note"] = (
            f"llama-bench --version unsupported (exit {version_record['exit_code']}); "
            "no version line in combined output"
        )
    meta["devices"] = parse_devices(meta["_captures"]["list_devices"])
    capabilities = detect_capabilities(help_texts)
    meta["capabilities"] = capabilities
    meta["capability_hash"] = capability_hash(capabilities)
    return meta


def discover_builds(engines_dir: Path) -> list[Path]:
    """Build roots under ``engines_dir`` (plan-m1 decision).

    ``engines_dir`` itself, its top-level directories and the directories under
    ``builds/``; only dirs whose layout contains a ``llama-server`` binary
    (bin/ or flat) count.
    Source/script dirs in :data:`SKIP_DIRS` are never scanned."""
    roots: list[Path] = []
    if not engines_dir.is_dir():
        return roots
    roots.append(engines_dir)
    for child in sorted(engines_dir.iterdir()):
        if not child.is_dir() or child.name in SKIP_DIRS:
            continue
        if child.name == "builds":
            roots += [p for p in sorted(child.iterdir()) if p.is_dir()]
        else:
            roots.append(child)
    return [p for p in roots if detect_layout(p) is not None]