"""Machine inventory: hostname, CPU, GPUs, memory, OS (plan-m1 deliverable 3).

Reads /proc, /sys/class/drm and (best effort) lspci. The discrete GPU is picked
by PCI/sysfs scan — the card with the most VRAM — never by enumeration order;
other GPU cards (e.g. the CPU's iGPU) are recorded separately in
``driver_info``. Nothing here loads a model or uses the GPU (SPEC 0.4).
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any

from ..core import hostos, meminfo
from ..core.meminfo import DRM_ROOT, parse_meminfo
from ..core.nvml import NvmlCard

CPUINFO_PATH = "/proc/cpuinfo"
MEMINFO_PATH = "/proc/meminfo"
OS_RELEASE_PATH = "/etc/os-release"

# PCI vendor ids of display-class GPUs worth recording.
GPU_VENDORS = {"0x1002": "AMD", "0x10de": "NVIDIA", "0x8086": "Intel"}

_CARD_RE = re.compile(r"^card\d+$")
LSPCI_TIMEOUT_S = 10


def read_meminfo() -> dict[str, int]:
    if hostos.lacks_proc(Path(MEMINFO_PATH).parent):
        return hostos.meminfo()
    with open(MEMINFO_PATH, encoding="utf-8") as fh:
        return parse_meminfo(fh.read())


def parse_cpuinfo(text: str) -> tuple[str | None, int | None]:
    """(/proc/cpuinfo model name, processor line count)."""
    model: str | None = None
    cores = 0
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        key = key.strip()
        if key == "model name" and model is None:
            model = rest.strip()
        elif key == "processor":
            cores += 1
    return model, cores or None


def read_cpu_model() -> str | None:
    try:
        with open(CPUINFO_PATH, encoding="utf-8") as fh:
            model, _cores = parse_cpuinfo(fh.read())
        return model
    except OSError:
        return hostos.cpu_model() if hostos.lacks_proc(Path(CPUINFO_PATH).parent) else None


def read_distribution() -> str | None:
    """PRETTY_NAME from /etc/os-release, "Windows 11" and the like, else None."""
    try:
        text = Path(OS_RELEASE_PATH).read_text(encoding="utf-8")
    except OSError:
        return f"Windows {platform.release()}" if hostos.IS_WINDOWS else None
    for line in text.splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip().strip('"')
    return None


def scan_gpu_cards(drm_root: str | Path | None = None) -> list[dict[str, Any]]:
    """One entry per ``cardN`` DRM device with readable PCI id files.

    ``device`` is resolved through its symlink so ``pci_id`` is the PCI
    address (e.g. ``0000:03:00.0``), not enumeration order. Connector dirs
    (``card0-DP-1`` ...) are ignored. ``drm_root=None`` reads :data:`DRM_ROOT`
    at call time (patchable in tests)."""
    cards: list[dict[str, Any]] = []
    root = Path(drm_root) if drm_root is not None else Path(DRM_ROOT)
    if not root.is_dir():
        return cards
    for card_dir in sorted(root.iterdir()):
        if not _CARD_RE.match(card_dir.name):
            continue
        device_dir = card_dir / "device"
        try:
            vendor = (device_dir / "vendor").read_text(encoding="utf-8").strip()
            device = (device_dir / "device").read_text(encoding="utf-8").strip()
            vram_raw = (device_dir / "mem_info_vram_total").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        cards.append({
            "card": card_dir.name,
            "pci_id": os.path.basename(os.path.realpath(device_dir)),
            "vendor": vendor,
            "device": device,
            "vendor_name": GPU_VENDORS.get(vendor),
            "vram_bytes": int(vram_raw) if vram_raw.isdigit() else None,
        })
    return cards


def gpu_name_from_lspci(vendor: str, device: str) -> str | None:
    """Best-effort marketing name for a PCI id via ``lspci -nn``; None on miss."""
    if not shutil.which("lspci"):
        return None
    # sysfs ids carry a 0x prefix; lspci -nn prints bare 4-hex pairs: [1002:73a5]
    lspci_id = f"{int(vendor, 16):04x}:{int(device, 16):04x}"
    try:
        proc = subprocess.run(
            ["lspci", "-nn"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=LSPCI_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in proc.stdout.splitlines():
        if f"[{lspci_id}]" not in line:
            continue
        # "03:00.0 VGA ... controller [0300]: <name> [1002:73a5] (rev c0)"
        head, _, _ = line.partition(f" [{lspci_id}]")
        _, _, desc = head.partition("]: ")
        return desc.strip() or None
    return None


def detect_machine(drm_root: str | Path | None = None) -> dict[str, Any]:
    """Full machine row (dict shape matches the ``machines`` table).

    ``drm_root=None`` reads :data:`DRM_ROOT` at call time; app callers pass
    ``config.sysfs_root`` (plan-m2: sysfs base paths are config-injectable)."""
    hostname = socket.gethostname()

    model, cores = None, None
    try:
        with open(CPUINFO_PATH, encoding="utf-8") as fh:
            model, cores = parse_cpuinfo(fh.read())
    except OSError:
        model = read_cpu_model()
    if cores is None:
        cores = os.cpu_count()

    mem: dict[str, int] = {}
    try:
        mem = read_meminfo()
    except OSError:
        pass
    ram_mb = mem["MemTotal"] // 1024 if "MemTotal" in mem else None
    swap_mb = mem["SwapTotal"] // 1024 if "SwapTotal" in mem else None

    distribution = read_distribution()

    cards = scan_gpu_cards(drm_root)
    gpu_cards = [c for c in cards if c["vendor"] in GPU_VENDORS]
    with_vram = [c for c in gpu_cards if c["vram_bytes"] is not None]
    primary = max(with_vram, key=lambda c: c["vram_bytes"]) if with_vram else None
    igpus = [c for c in gpu_cards if c is not primary]

    gpu_name = None
    if primary is not None:
        gpu_name = gpu_name_from_lspci(primary["vendor"], primary["device"])
    elif str(drm_root if drm_root is not None else DRM_ROOT) == meminfo.DRM_ROOT:
        # sysfs has no memory size for NVIDIA cards, and Windows has no sysfs.
        nvidia = NvmlCard.open()
        if nvidia is not None:
            primary = {"vendor": "0x10de", **nvidia.facts()}
            gpu_name = primary["name"]
            igpus = [c for c in igpus if c["pci_id"] != primary["pci_id"]]

    driver_info: dict[str, Any] = {
        "gpu_vendor": primary["vendor"] if primary else None,
        "gpu_device": primary["device"] if primary else None,
        "igpu": [
            {"card": c["card"], "pci_id": c["pci_id"], "vendor": c["vendor"],
             "device": c["device"], "vendor_name": c["vendor_name"],
             "vram_bytes": c["vram_bytes"]}
            for c in igpus
        ],
        "kernel": platform.release(),
        "distribution": distribution,
    }
    return {
        "hostname": hostname,
        "cpu": model,
        "cpu_cores": cores,
        "gpu_name": gpu_name,
        "gpu_pci_id": primary["pci_id"] if primary else None,
        "vram_mb": (primary["vram_bytes"] // (1024 * 1024)
                    if primary and primary["vram_bytes"] else None),
        "ram_mb": ram_mb,
        "swap_mb": swap_mb,
        "os": distribution,
        "driver_info": driver_info,
    }