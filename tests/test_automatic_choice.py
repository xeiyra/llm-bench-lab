"""With nothing configured, the lab picks the build and the graphics card."""

from __future__ import annotations

from lbl.config import Config
from lbl.gate import resolve_device
from lbl.services.simple import _pick_build, _pick_device

IGPU = {"device": "ROCm1", "vram_mb": 15593, "is_igpu": True}
BLAS = {"device": "BLAS", "vram_mb": 0, "is_igpu": False}
CARD = {"device": "CUDA0", "vram_mb": 24576, "is_igpu": False}


def build(build_id, number, devices, label="b"):
    return {"id": build_id, "label": label, "server_path": "/opt/llama.cpp/llama-server",
            "version_string": f"1.0 (build {number}, commit abcdef0)" if number else None,
            "devices": devices}


def test_newest_build_that_sees_a_card():
    builds = [build(1, 9000, [CARD]), build(2, 8000, [CARD]), build(3, 9500, [BLAS]),
              build(4, None, [CARD])]
    assert _pick_build(builds, Config())["id"] == 1


def test_unknown_build_numbers_fall_back_to_the_last_detected():
    builds = [build(1, None, [CARD]), build(2, None, [CARD])]
    assert _pick_build(builds, Config())["id"] == 2


def test_configured_build_wins():
    builds = [build(1, 8000, [CARD], label="mine"), build(2, 9000, [CARD])]
    assert _pick_build(builds, Config(default_build="mine"))["id"] == 1


def test_first_real_card():
    devices = [BLAS, IGPU, CARD]
    assert _pick_device({"devices": devices}, Config()) == "CUDA0"
    assert resolve_device({}, None, [], devices) == "CUDA0"
    assert _pick_device({"devices": [BLAS, IGPU]}, Config()) is None
    assert resolve_device({}, None, [], [BLAS, IGPU]) == ""


def test_named_device_beats_the_automatic_one():
    devices = [CARD, {"device": "Vulkan0", "vram_mb": 24576, "is_igpu": False}]
    config = Config(default_devices=["Vulkan0"])
    assert _pick_device({"devices": devices}, config) == "Vulkan0"
    assert resolve_device({}, None, config.default_devices, devices) == "Vulkan0"
    assert resolve_device({"device": "CUDA0"}, ["Vulkan0"], [], devices) == "CUDA0"
