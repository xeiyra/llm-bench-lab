"""NVIDIA card facts and readings from the driver's own library (NVML).

Loaded with ctypes: the driver installs it on Linux and Windows, so nothing is
added to the project, and one reading takes far less time than starting
``nvidia-smi`` twice a second would. Read-only calls only. Every failure means
"not available" (None), never an error.
"""

from __future__ import annotations

import ctypes
import os
from typing import Any

_LIBRARY = "nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1"
_BYTES_PER_MB = 1024 * 1024
_CLOCK_GRAPHICS, _CLOCK_MEMORY = 0, 2
_TEMPERATURE_GPU = 0


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong)]


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _PciInfo(ctypes.Structure):
    _fields_ = [("bus_id_legacy", ctypes.c_char * 16), ("domain", ctypes.c_uint),
                ("bus", ctypes.c_uint), ("device", ctypes.c_uint),
                ("pci_device_id", ctypes.c_uint), ("pci_subsystem_id", ctypes.c_uint),
                ("bus_id", ctypes.c_char * 32)]


class NvmlCard:
    """The NVIDIA card with the most memory."""

    def __init__(self, lib: Any, handle: Any):
        self._lib = lib
        self._handle = handle

    @classmethod
    def open(cls) -> NvmlCard | None:
        try:
            if os.name == "nt":
                # From System32 only, where the driver puts it.
                lib = ctypes.WinDLL(_LIBRARY, winmode=0x00000800)
            else:
                lib = ctypes.CDLL(_LIBRARY)
            if lib.nvmlInit_v2() != 0:
                return None
            count = ctypes.c_uint()
            if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
                return None
            cards = []
            for index in range(count.value):
                handle = ctypes.c_void_p()
                if lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) == 0:
                    cards.append(cls(lib, handle))
        except (OSError, AttributeError):
            return None
        return max(cards, key=lambda card: card._memory()[0] or 0, default=None)

    def _call(self, name: str, *args: Any) -> bool:
        try:
            return getattr(self._lib, name)(self._handle, *args) == 0
        except (OSError, AttributeError):
            return False

    def _uint(self, name: str, *args: Any) -> int | None:
        value = ctypes.c_uint()
        return value.value if self._call(name, *args, ctypes.byref(value)) else None

    def _memory(self) -> tuple[int | None, int | None, int | None]:
        """(total, used, free) in bytes."""
        memory = _Memory()
        if not self._call("nvmlDeviceGetMemoryInfo", ctypes.byref(memory)):
            return None, None, None
        return memory.total, memory.used, memory.free

    def facts(self) -> dict[str, Any]:
        """``{name, pci_id, device, vram_bytes}``."""
        name = ctypes.create_string_buffer(96)
        named = self._call("nvmlDeviceGetName", name, ctypes.c_uint(len(name)))
        pci = _PciInfo()
        located = self._call("nvmlDeviceGetPciInfo_v3", ctypes.byref(pci))
        return {
            "name": name.value.decode("utf-8", "replace") if named else None,
            # As Linux writes it: 0000:01:00.0
            "pci_id": f"{pci.domain:04x}:{pci.bus:02x}:{pci.device:02x}.0" if located else None,
            "device": f"0x{pci.pci_device_id >> 16:04x}" if located else None,
            "vram_bytes": self._memory()[0],
        }

    def read(self) -> dict[str, Any]:
        """One reading in the telemetry's field names. NVIDIA gives no hot-spot
        temperature here, and the fan in percent rather than rpm."""
        _total, used, free = self._memory()
        busy = _Utilization()
        has_busy = self._call("nvmlDeviceGetUtilizationRates", ctypes.byref(busy))
        power_mw = self._uint("nvmlDeviceGetPowerUsage")
        return {
            "vram_used_mb": round(used / _BYTES_PER_MB, 1) if used is not None else None,
            "vram_free_mb": round(free / _BYTES_PER_MB, 1) if free is not None else None,
            "gpu_util_pct": busy.gpu if has_busy else None,
            "gpu_clock_mhz": self._uint("nvmlDeviceGetClockInfo", _CLOCK_GRAPHICS),
            "mem_clock_mhz": self._uint("nvmlDeviceGetClockInfo", _CLOCK_MEMORY),
            "power_w": round(power_mw / 1000, 2) if power_mw is not None else None,
            "temp_edge_c": self._uint("nvmlDeviceGetTemperature", _TEMPERATURE_GPU),
            "temp_junction_c": None,
            "fan_rpm": None,
        }
