"""Machine detection tests via monkeypatched /proc reads, an injected drm_root
and stubbed lspci (plan-m1 deliverable 8; acceptance A2/A4 machine facts)."""

import os

import pytest

from lbl.core import hostos
from lbl.services import machine as machine_module

CPUINFO = (
    "processor\t: 0\n"
    "model name\t: AMD Ryzen 5 7600 6-Core Processor\n"
    "processor\t: 1\n"
    "model name\t: AMD Ryzen 5 7600 6-Core Processor\n"
    "processor\t: 2\n"
    "model name\t: AMD Ryzen 5 7600 6-Core Processor\n"
    "processor\t: 3\n"
    "model name\t: AMD Ryzen 5 7600 6-Core Processor\n"
)
MEMINFO = (
    "MemTotal:       31935772 kB\n"
    "MemFree:         1048576 kB\n"
    "MemAvailable:   19264200 kB\n"
    "SwapTotal:      31935484 kB\n"
    "SwapFree:              0 kB\n"
)
OS_RELEASE = 'NAME="CachyOS Linux"\nPRETTY_NAME="CachyOS"\nID=cachyos\n'


# The fake sysfs has a folder per PCI address, such as 0000:03:00.0.
linux_names = pytest.mark.skipif(hostos.IS_WINDOWS, reason="Windows file names cannot contain colons")


def make_fake_sysfs(root, cards):
    """cards: [(card_name, pci_addr, vendor, device, vram_bytes_or_None)].

    Mirrors the real layout: ``drm/cardN`` is a directory whose ``device``
    entry symlinks to the PCI device dir holding vendor/device/vram files."""
    pci_root = root / "pci"
    pci_root.mkdir(exist_ok=True)
    drm = root / "drm"
    drm.mkdir(exist_ok=True)
    for card_name, pci_addr, vendor, device, vram in cards:
        dev = pci_root / pci_addr
        dev.mkdir(exist_ok=True)
        (dev / "vendor").write_text(vendor + "\n")
        (dev / "device").write_text(device + "\n")
        if vram is not None:
            (dev / "mem_info_vram_total").write_text(str(vram) + "\n")
        card = drm / card_name
        card.mkdir(exist_ok=True)
        (card / "device").symlink_to(dev)
    (drm / "card0-DP-1").mkdir(exist_ok=True)  # connector dir: must be ignored
    return drm


def patch_sources(monkeypatch, tmp_path, cards, *, cpuinfo=CPUINFO, with_lspci=True):
    cpuinfo_path = tmp_path / "cpuinfo"
    if cpuinfo is None:
        cpuinfo_path = tmp_path / "absent-cpuinfo"  # nonexistent: missing-file case
    else:
        cpuinfo_path.write_text(cpuinfo)
    meminfo_path = tmp_path / "meminfo"
    meminfo_path.write_text(MEMINFO)
    osrelease_path = tmp_path / "os-release"
    osrelease_path.write_text(OS_RELEASE)
    drm = make_fake_sysfs(tmp_path, cards)
    monkeypatch.setattr(machine_module, "CPUINFO_PATH", str(cpuinfo_path))
    monkeypatch.setattr(machine_module, "MEMINFO_PATH", str(meminfo_path))
    monkeypatch.setattr(machine_module, "OS_RELEASE_PATH", str(osrelease_path))
    monkeypatch.setattr(
        machine_module, "gpu_name_from_lspci",
        (lambda v, d: "AMD Radeon RX 6950 XT") if with_lspci else (lambda v, d: None),
    )
    return drm


@linux_names
def test_detect_machine_dgpu_by_pci_not_enumeration_order(tmp_path, monkeypatch):
    # card0 is the iGPU here: the dGPU must be chosen by VRAM/PCI, not order.
    drm = patch_sources(monkeypatch, tmp_path, [
        ("card0", "0000:13:00.0", "0x1002", "0x164e", 536870912),
        ("card1", "0000:03:00.0", "0x1002", "0x73a5", 17163091968),
    ])
    row = machine_module.detect_machine(drm_root=drm)

    assert row["cpu"] == "AMD Ryzen 5 7600 6-Core Processor"
    assert row["cpu_cores"] == 4
    assert row["ram_mb"] == 31935772 // 1024
    assert row["swap_mb"] == 31935484 // 1024
    assert row["os"] == "CachyOS"
    assert row["driver_info"]["kernel"]
    assert row["gpu_name"] == "AMD Radeon RX 6950 XT"
    assert row["gpu_pci_id"] == "0000:03:00.0"
    assert row["vram_mb"] == 17163091968 // (1024 * 1024)  # 16368, matches --list-devices
    igpu = row["driver_info"]["igpu"]
    assert len(igpu) == 1
    assert igpu[0]["card"] == "card0"
    assert igpu[0]["pci_id"] == "0000:13:00.0"
    assert igpu[0]["vram_bytes"] == 536870912


def test_detect_machine_no_gpu(tmp_path, monkeypatch):
    drm = patch_sources(monkeypatch, tmp_path, [], with_lspci=False)
    row = machine_module.detect_machine(drm_root=drm)
    assert row["gpu_name"] is None
    assert row["gpu_pci_id"] is None
    assert row["vram_mb"] is None
    assert row["driver_info"]["igpu"] == []


def test_detect_machine_missing_cpuinfo(tmp_path, monkeypatch):
    drm = patch_sources(monkeypatch, tmp_path, [], cpuinfo=None, with_lspci=False)
    row = machine_module.detect_machine(drm_root=drm)
    assert row["cpu"] is None
    assert row["cpu_cores"] == os.cpu_count()


def test_read_cpu_model_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(machine_module, "CPUINFO_PATH", str(tmp_path / "absent"))
    assert machine_module.read_cpu_model() is None


@linux_names
def test_scan_gpu_cards_ignores_connector_dirs(tmp_path, monkeypatch):
    patch_sources(monkeypatch, tmp_path, [
        ("card0", "0000:03:00.0", "0x1002", "0x73a5", 17163091968),
    ])
    drm = tmp_path / "drm"
    cards = machine_module.scan_gpu_cards(drm)
    assert [c["card"] for c in cards] == ["card0"]
    assert cards[0]["pci_id"] == "0000:03:00.0"
    assert cards[0]["vendor_name"] == "AMD"


def test_gpu_name_from_lspci(monkeypatch):
    lspci_out = (
        "03:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. "
        "[AMD/ATI] Navi 21 [Radeon RX 6950 XT] [1002:73a5] (rev c0)\n"
    )

    class FakeProc:
        stdout = lspci_out

    monkeypatch.setattr(machine_module.shutil, "which", lambda name: "/usr/bin/lspci")
    monkeypatch.setattr(machine_module.subprocess, "run", lambda *a, **k: FakeProc())
    # sysfs 0x-prefixed ids must match lspci's bare-hex [1002:73a5] form
    assert machine_module.gpu_name_from_lspci("0x1002", "0x73a5") == (
        "Advanced Micro Devices, Inc. [AMD/ATI] Navi 21 [Radeon RX 6950 XT]"
    )
    assert machine_module.gpu_name_from_lspci("0x1002", "0x9999") is None

    monkeypatch.setattr(machine_module.shutil, "which", lambda name: None)
    assert machine_module.gpu_name_from_lspci("0x1002", "0x73a5") is None