"""Telemetry (SPEC §5.4 step 6, §11): GPU sysfs + RAM sources + 2 Hz sampler.

``GpuTelemetry`` is an interface with an AMD sysfs implementation (card picked
by PCI device id, never enumeration order; hwmon read by label edge/junction/
sclk/mclk; missing metrics are None, never trial failures) and a scripted fake
for tests (plan-m2: tests never read live fluctuating sysfs values). RAM comes
from ``{proc_root}/meminfo`` (MemAvailable, swap used = SwapTotal - SwapFree)
and the child tree from psutil's PPid walk + ``{proc_root}/<pid>/status``
(VmRSS/VmSwap). ``ram_pressure_abort`` fires when MemAvailable drops below the
floor or swap use grows over the trial's baseline by the threshold.
"""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import Any, Callable, Protocol

import psutil

from ..core import hostos
from ..core.meminfo import DRM_ROOT, read_meminfo
from ..core.nvml import NvmlCard

BYTES_PER_MB = 1024 * 1024

AMD_VENDOR = "0x1002"
NVIDIA_VENDOR = "0x10de"
# Below this an AMD card is taken for the processor's own graphics.
MIN_CARD_VRAM_BYTES = 2 * 1024 ** 3

# Sample fields persisted in resource_samples (SPEC §4). Missing -> None.
GPU_FIELDS = (
    "vram_used_mb", "vram_free_mb", "gpu_util_pct", "gpu_clock_mhz",
    "mem_clock_mhz", "power_w", "temp_edge_c", "temp_junction_c", "fan_rpm",
)


class GpuTelemetry(Protocol):
    """One GPU reading; every field optional (None = not available)."""

    def read(self) -> dict[str, Any]: ...


class AmdSysfsTelemetry:
    """AMD sysfs telemetry (plan-m2 P6). Selects the DRM card by PCI device id
    (``card*/device/device`` content), never by enumeration order, so the iGPU
    is ignored. With no id, the AMD card with the most VRAM (at least
    ``MIN_CARD_VRAM_BYTES``), and none at all when an NVIDIA card is present,
    because that is then the likely one being measured. hwmon sensors are mapped
    by label (edge/junction, sclk/mclk), not by index; ``power1_average`` is µW,
    temps m°C, clocks Hz."""

    def __init__(self, sysfs_root: str | Path = DRM_ROOT,
                 device_id: str = ""):
        self.root = Path(sysfs_root)
        self.device_id = device_id.lower()
        self._device_dir: Path | None = None
        self._resolved = False

    def _find_device_dir(self) -> Path | None:
        if self._resolved:
            return self._device_dir
        self._resolved = True
        if not self.device_id:
            self._device_dir = self._largest_amd_card()
            return self._device_dir
        for card in sorted(self.root.glob("card*")):
            dev = card / "device"
            try:
                pci = (dev / "device").read_text(encoding="utf-8").strip().lower()
            except OSError:
                continue
            if pci == self.device_id:
                self._device_dir = dev
                return dev
        return None

    def _largest_amd_card(self) -> Path | None:
        best: tuple[int, Path] | None = None
        for card in sorted(self.root.glob("card*")):
            dev = card / "device"
            try:
                vendor = (dev / "vendor").read_text(encoding="utf-8").strip().lower()
            except OSError:
                continue
            if vendor == NVIDIA_VENDOR:
                return None
            total = self._read_int(dev / "mem_info_vram_total")
            if (vendor == AMD_VENDOR and total is not None and total >= MIN_CARD_VRAM_BYTES
                    and (best is None or total > best[0])):
                best = (total, dev)
        return best[1] if best else None

    @staticmethod
    def _read_int(path: Path) -> int | None:
        try:
            return int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None

    def _hwmon_dir(self) -> Path | None:
        dev = self._find_device_dir()
        if dev is None:
            return None
        for hwm in sorted((dev / "hwmon").glob("hwmon*")):
            return hwm
        return None

    def _labeled_sensors(self) -> dict[str, int]:
        """hwmon sensors keyed by their label file (temp1_label etc.)."""
        out: dict[str, int] = {}
        hwm = self._hwmon_dir()
        if hwm is None:
            return out
        for i in range(1, 9):
            label = self._read_int_path(hwm, f"temp{i}_label")
            value = self._read_int(hwm / f"temp{i}_input")
            if label and value is not None:
                out[label] = value
        for i in range(1, 9):
            label = self._read_int_path(hwm, f"freq{i}_label")
            value = self._read_int(hwm / f"freq{i}_input")
            if label and value is not None:
                out[label] = value
        return out

    @staticmethod
    def _read_int_path(hwm: Path, name: str) -> str | None:
        try:
            return (hwm / name).read_text(encoding="utf-8").strip()
        except OSError:
            return None

    def read(self) -> dict[str, Any]:
        dev = self._find_device_dir()
        if dev is None:
            return {field: None for field in GPU_FIELDS}
        hwm = self._hwmon_dir()
        used = self._read_int(dev / "mem_info_vram_used")
        total = self._read_int(dev / "mem_info_vram_total")
        busy = self._read_int(dev / "gpu_busy_percent")
        sensors = self._labeled_sensors()
        power_uw = self._read_int(hwm / "power1_average") if hwm else None
        fan = self._read_int(hwm / "fan1_input") if hwm else None
        edge = sensors.get("edge")
        junction = sensors.get("junction")
        sclk = sensors.get("sclk")
        mclk = sensors.get("mclk")
        return {
            "vram_used_mb": round(used / BYTES_PER_MB, 1) if used is not None else None,
            "vram_free_mb": round((total - used) / BYTES_PER_MB, 1)
            if used is not None and total is not None else None,
            "gpu_util_pct": busy,
            "gpu_clock_mhz": round(sclk / 1e6, 1) if sclk is not None else None,
            "mem_clock_mhz": round(mclk / 1e6, 1) if mclk is not None else None,
            "power_w": round(power_uw / 1e6, 2) if power_uw is not None else None,
            "temp_edge_c": round(edge / 1000, 1) if edge is not None else None,
            "temp_junction_c": round(junction / 1000, 1) if junction is not None else None,
            "fan_rpm": fan,
        }


def default_gpu_telemetry(sysfs_root: str | Path = DRM_ROOT, device_id: str = "") -> GpuTelemetry:
    """The AMD card's readings when there is one to read (or one was asked for),
    else the NVIDIA driver's. An injected ``sysfs_root`` never reads a live card."""
    amd = AmdSysfsTelemetry(sysfs_root, device_id)
    if device_id or str(sysfs_root) != DRM_ROOT or amd._find_device_dir() is not None:
        return amd
    return NvmlCard.open() or amd


class ProcRamSource:
    """MemAvailable + swap-used (MiB) from ``{proc_root}/meminfo`` (kB)."""

    def __init__(self, proc_root: str | Path = "/proc"):
        self.proc_root = proc_root

    def read(self) -> dict[str, Any]:
        try:
            mem = read_meminfo(self.proc_root)
        except OSError:
            return {"ram_available_mb": None, "swap_used_mb": None}
        available = mem.get("MemAvailable")
        swap_total = mem.get("SwapTotal")
        swap_free = mem.get("SwapFree")
        return {
            "ram_available_mb": round(available / 1024, 1) if available is not None else None,
            "swap_used_mb": round((swap_total - swap_free) / 1024, 1)
            if swap_total is not None and swap_free is not None else None,
        }


_STATUS_MEM_RE = re.compile(r"^(VmRSS|VmSwap):\s+(\d+)\s+kB", re.MULTILINE)


def _status_mem(pid: int, proc_root: str | Path) -> tuple[float, float] | None:
    """(rss_mb, swap_mb) from one process's status file; None when unreadable."""
    try:
        text = Path(proc_root, str(pid), "status").read_text(encoding="utf-8")
    except OSError:
        return None
    values = {m.group(1): int(m.group(2)) for m in _STATUS_MEM_RE.finditer(text)}
    if "VmRSS" not in values:
        return None
    return values["VmRSS"] / 1024, values.get("VmSwap", 0) / 1024


def child_tree_memory(pid: int, proc_root: str | Path = "/proc"
                      ) -> tuple[float, float | None] | None:
    """(rss_mb, swap_mb) summed over the process tree rooted at ``pid``: the
    psutil PPid walk enumerates the tree, VmRSS/VmSwap come from
    ``{proc_root}/<pid>/status`` (injectable for tests). None when the root is
    gone (process exited). Windows keeps no swap figure per process: None."""
    try:
        root = psutil.Process(pid)
        pids = [pid] + [child.pid for child in root.children(recursive=True)]
    except psutil.Error:
        return None
    rss = swap = 0.0
    swap_known = not hostos.IS_WINDOWS
    for tree_pid in pids:
        mem = _status_mem(tree_pid, proc_root)
        if mem is not None:
            rss += mem[0]
            swap += mem[1]
            swap_known = True
        else:
            rss += hostos.process_rss_mb(tree_pid) or 0.0
    return rss, swap if swap_known else None


class TelemetrySampler:
    """Samples at ``interval_hz`` (default 2 Hz, config-injectable). Each sample
    carries ``t_offset_ms`` from sampler start and the current ``phase``; the
    ram-pressure evaluation runs against the injected sources on every sample.
    ``pid`` is set by the runner once the child process is launched."""

    def __init__(self, *, gpu: GpuTelemetry, ram: Any, interval_hz: float = 2.0,
                 floor_mb: float = 1024.0, swap_delta_mb: float = 512.0,
                 child_mem: Callable[[int], tuple[float, float] | None] | None = None):
        self.gpu = gpu
        self.ram = ram
        self.interval_hz = interval_hz
        self.floor_mb = floor_mb
        self.swap_delta_mb = swap_delta_mb
        self.child_mem = child_mem
        self.pid: int | None = None
        self.phase = "preflight"
        self._start = time.monotonic()
        self._baseline_swap_mb: float | None = None
        self._last_ram: dict[str, Any] = {}

    def note_baseline(self) -> None:
        """Record swap use at trial start (the ram_pressure abort delta anchor)."""
        used = (self.ram.read() or {}).get("swap_used_mb")
        self._baseline_swap_mb = float(used) if used is not None else 0.0

    def collect(self) -> dict[str, Any]:
        gpu = self.gpu.read() or {}
        ram = self.ram.read() or {}
        self._last_ram = ram
        child = self.child_mem(self.pid) if (self.pid is not None and self.child_mem) else None
        sample: dict[str, Any] = {
            "t_offset_ms": int((time.monotonic() - self._start) * 1000),
            "phase": self.phase,
        }
        for field in GPU_FIELDS:
            sample[field] = gpu.get(field)
        sample["ram_available_mb"] = ram.get("ram_available_mb")
        sample["child_rss_mb"] = round(child[0], 1) if child else None
        sample["child_swap_mb"] = (round(child[1], 1)
                                   if child and child[1] is not None else None)
        return sample

    def ram_pressure(self) -> str | None:
        """None, or the abort reason when MemAvailable < floor or swap use grew
        over the baseline by more than ``swap_delta_mb`` (SPEC 5.4 step 6)."""
        available = self._last_ram.get("ram_available_mb")
        if available is not None and available < self.floor_mb:
            return f"MemAvailable {available:.0f} MiB < floor {self.floor_mb:.0f} MiB"
        used = self._last_ram.get("swap_used_mb")
        if used is not None and self._baseline_swap_mb is not None:
            delta = used - self._baseline_swap_mb
            if delta > self.swap_delta_mb:
                return f"swap use grew {delta:.0f} MiB > {self.swap_delta_mb:.0f} MiB"
        return None

    async def run(self, on_sample: Callable[[dict[str, Any]], None],
                  on_abort: Callable[[str], None], stop: asyncio.Event) -> None:
        """Sampling loop until ``stop`` is set or ram pressure aborts.
        ``on_abort`` runs before the loop exits (the runner records the abort)."""
        interval = 1.0 / self.interval_hz if self.interval_hz > 0 else 0.5
        while not stop.is_set():
            on_sample(self.collect())
            reason = self.ram_pressure()
            if reason:
                on_abort(reason)
                return
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue