"""Build inventory service (plan-m1 deliverable 3).

Detects builds under the engines dir by directory scan plus the allowed
read-only invocations (``--version``/``--help``/``--list-devices``, SPEC 0.4 —
no model is loaded). Rows carry layout, tool paths, version/commit, backend,
the device table with ``is_igpu`` flags and the capability inventory.

iGPU rule (plan-m1 decision): a device is an iGPU when its description
matches the /proc/cpuinfo model name (case-insensitive) or its Vulkan line
shows ``uma: 1``. Default-device resolution excludes iGPU devices; the device
table itself keeps every entry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import Config
from ..core import capability
from ..db.repo import insert_machine, list_builds, list_models, upsert_build, upsert_model
from . import machine
from .models import scan_roots

# GPU backend priority by the shared libraries shipped next to the binaries.
_BACKEND_NEEDLES = (("libggml-hip", "rocm"), ("libggml-cuda", "cuda"), ("libggml-vulkan", "vulkan"))


def _library_names(folder: Path) -> set[str]:
    """The ggml libraries in a folder, by their Linux names (Windows has no
    "lib" in front)."""
    return ({p.name for p in Path(folder).glob("libggml-*.so*")}
            | {f"lib{p.name}" for p in Path(folder).glob("ggml-*.dll")})


def detect_backend(bin_dir: Path, lib_dir: Path) -> str | None:
    """Primary backend from the ggml libraries present: rocm > cuda > vulkan > cpu."""
    names = _library_names(bin_dir)
    if Path(lib_dir) != Path(bin_dir):
        names |= _library_names(lib_dir)
    joined = " ".join(names)
    for needle, backend in _BACKEND_NEEDLES:
        if needle in joined:
            return backend
    if "libggml-blas" in joined:
        return "cpu"
    return None


def annotate_devices(list_devices_text: str, cpu_model: str | None) -> list[dict[str, Any]]:
    """M0 device table + ``is_igpu`` per device (name match or Vulkan ``uma: 1``)."""
    devices = capability.parse_devices(list_devices_text)
    uma_flags = capability.parse_vulkan_uma_flags(list_devices_text)
    cpu_lower = cpu_model.lower() if cpu_model else None
    for device in devices:
        device["is_igpu"] = bool(uma_flags.get(device["device"])) or (
            cpu_lower is not None and cpu_lower in device["description"].lower()
        )
    return devices


def _version_string(version: dict | None) -> str | None:
    if not version:
        return None
    return f"{version['version']} (build {version['build']}, commit {version['commit']})"


def build_row(root: Path, cpu_model: str | None = None) -> dict[str, Any] | None:
    """One build row for a candidate root; None when it is not a build."""
    layout = capability.detect_layout(root)
    if layout is None:
        return None
    if cpu_model is None:
        cpu_model = machine.read_cpu_model()
    meta = capability.scan_build(root)
    version = meta["version"]
    build_flags: dict[str, Any] = {"layout": meta["layout"]}
    if version is None:
        # Old builds: llama-bench --version exits 1 printing help, but their
        # llama-server still reports the version. Same allowed invocation
        # (SPEC 0.4), same LD_LIBRARY_PATH/timeout via run_invocation.
        server = capability.run_invocation(
            Path(meta["bin_dir"]), Path(meta["lib_dir"]),
            "llama-server", ["--version"],
        )
        version = capability.parse_version(capability.combined(server))
        if version is not None:
            build_flags["version_source"] = "llama-server"
        else:
            build_flags["version_note"] = (
                f"llama-bench --version unsupported (exit {meta['invocations']['version']['exit_code']}); "
                f"llama-server --version exit {server['exit_code']}"
                + (f" ({server['note']})" if server["note"] else "")
                + "; no parseable version line in either output"
            )
    return {
        "label": meta["label"],
        "root_dir": meta["root_dir"],
        "bin_dir": meta["bin_dir"],
        "lib_dir": meta["lib_dir"],
        "server_path": meta["tools"]["llama-server"],
        "bench_path": meta["tools"]["llama-bench"],
        "perplexity_path": meta["tools"]["llama-perplexity"],
        "git_commit": version["commit"] if version else None,
        "backend": detect_backend(Path(meta["bin_dir"]), Path(meta["lib_dir"])),
        "version_string": _version_string(version),
        "devices": annotate_devices(meta["_captures"]["list_devices"], cpu_model),
        "capabilities": meta["capabilities"],
        "capability_hash": meta["capability_hash"],
        "build_flags": build_flags,
    }


def detect_builds(engines_dir: Path, cpu_model: str | None = None) -> list[dict[str, Any]]:
    """All build rows under ``engines_dir`` (plan-m1 discovery scope)."""
    if cpu_model is None:
        cpu_model = machine.read_cpu_model()
    rows = []
    for root in capability.discover_builds(engines_dir):
        row = build_row(root, cpu_model)
        if row is not None:
            rows.append(row)
    return rows


def scan_if_empty(conn, config: Config) -> None:
    """Record the builds and models the config points at when none are recorded
    yet, so that a new install works without a visit to the Builds and Models
    pages. Once something is recorded, only those pages scan again."""
    if not list_builds(conn):
        rows = detect_builds(config.engines_dir)
        if rows:
            machine_id = insert_machine(conn, machine.detect_machine(config.sysfs_root))
            for row in rows:
                upsert_build(conn, {**row, "machine_id": machine_id})
    if not list_models(conn):
        for row in scan_roots(config.model_roots):
            upsert_model(conn, row)


def resolve_default_devices(configured: list[str], device_table: list[dict[str, Any]]) -> list[str]:
    """Configured default devices minus any flagged iGPU (plan-m1 A4). With
    none configured, the first graphics card."""
    if not configured:
        first = capability.first_gpu(device_table)
        return [first] if first else []
    igpu = {d["device"] for d in device_table if d.get("is_igpu")}
    return [name for name in configured if name not in igpu]