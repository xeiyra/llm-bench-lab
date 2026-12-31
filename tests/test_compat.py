import json
from pathlib import Path

import pytest

import compat
from lbl.core import hostos

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "builds"

# P3/P9: --version prints to stderr behind device-init noise; stdout is empty.
VERSION_OUTPUT = (
    "ggml_cuda_init: found 2 ROCm devices (Total VRAM: 31961 MiB):\n"
    "  Device 0: AMD Radeon RX 6950 XT, gfx1030 (0x1030), VMM: no, Wave Size: 32, VRAM: 16368 MiB\n"
    "version: 1.2.0-dev (build 13385, commit 451ada150)\n"
    "built with GNU 16.2.1 for Linux x86_64\n"
)

# P5: b11223 llama-bench --version exits 1 printing help; no version line.
B11223_VERSION_OUTPUT = (
    "usage: ./builds/b11223/llama-bench [options]\n"
    "\n"
    "options:\n"
    "  -h, --help\n"
    "ggml_cuda_init: found 2 ROCm devices (Total VRAM: 31961 MiB):\n"
    "error: invalid parameter for argument: --version\n"
)

DEVICE_OUTPUT = (
    "Available devices:\n"
    "  ROCm0: AMD Radeon RX 6950 XT (16368 MiB, 16336 MiB free)\n"
    "  ROCm1: AMD Ryzen 5 7600 6-Core Processor (15593 MiB, 15585 MiB free)\n"
    "  Vulkan0: AMD Radeon RX 6950 XT (RADV NAVI21) (16384 MiB, 165 MiB free)\n"
    "  Vulkan1: AMD Ryzen 5 7600 6-Core Processor (RADV RAPHAEL_MENDOCINO) (16105 MiB, 16071 MiB free)\n"
    "  BLAS: OpenBLAS (0 MiB, 0 MiB free)\n"
)


def test_parse_version_line_with_stderr_noise():
    parsed = compat.parse_version(VERSION_OUTPUT)
    assert parsed == {"version": "1.2.0-dev", "build": 13385, "commit": "451ada150"}


def test_parse_version_unsupported_returns_none():
    assert compat.parse_version(B11223_VERSION_OUTPUT) is None


def test_parse_device_table():
    devices = compat.parse_devices(DEVICE_OUTPUT)
    assert devices[0] == {
        "device": "ROCm0",
        "description": "AMD Radeon RX 6950 XT",
        "vram_mb": 16368,
        "free_mb": 16336,
    }
    by_name = {d["device"]: d for d in devices}
    assert by_name["ROCm1"]["vram_mb"] == 15593
    # description containing parentheses (Vulkan driver string)
    assert by_name["Vulkan0"]["description"] == "AMD Radeon RX 6950 XT (RADV NAVI21)"
    assert by_name["Vulkan0"]["free_mb"] == 165
    assert by_name["BLAS"]["vram_mb"] == 0


def test_detect_layout_bin(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / hostos.program_file("llama-server")).write_text("")
    layout, bin_dir, lib_dir = compat.detect_layout(tmp_path)
    assert layout == "bin"
    assert bin_dir == tmp_path / "bin"
    assert lib_dir == tmp_path / "bin"


def test_detect_layout_flat(tmp_path):
    (tmp_path / hostos.program_file("llama-server")).write_text("")
    (tmp_path / "libggml-base.so").write_text("")
    layout, bin_dir, lib_dir = compat.detect_layout(tmp_path)
    assert layout == "flat"
    assert bin_dir == tmp_path
    assert lib_dir == tmp_path


def test_detect_layout_unknown(tmp_path):
    assert compat.detect_layout(tmp_path) is None


def test_flag_presence_word_boundaries():
    assert compat.flag_present("--fit", "-fit,  --fit [on|off]")
    assert not compat.flag_present("--fit", "-fitt, --fit-target MiB0,MiB1")
    assert compat.flag_present("-c", "-c,    --ctx-size N")
    assert not compat.flag_present("-c", "-ctk,  --cache-type-k TYPE")
    assert not compat.flag_present("--reasoning", "--reasoning-effort LEVEL")
    assert compat.flag_present("--moe-cache-mib", "--moe-cache-mib N")
    assert not compat.flag_present("-t", "-tb, --threads-batch N")


def test_detect_capabilities_matrix():
    server_help = (
        "-fit,  --fit [on|off]\n"
        "-fitt, --fit-target MiB0,MiB1\n"
        "--moe-cache-mib N\n"
        "--reasoning-budget N\n"
    )
    bench_help = "-fitt, --fit-target <MiB>\n-lzm, --lazy-mode <on|auto|off>\n"
    caps = compat.detect_capabilities(
        {"llama-server": server_help, "llama-bench": bench_help}
    )
    assert caps["llama-server"]["moe_cache_mib"] is True
    assert caps["llama-bench"]["moe_cache_mib"] is False
    assert caps["llama-bench"]["lazy_mode"] is True
    assert caps["llama-server"]["lazy_mode"] is False
    assert caps["llama-server"]["fit"] is True
    assert caps["llama-server"]["fit_target"] is True
    assert caps["llama-bench"]["fit"] is True  # bench fit knob is -fitt
    assert caps["llama-server"]["reasoning_budget"] is True

    # -fitt alone must not light up the -fit/--fit capability
    partial = compat.detect_capabilities(
        {"llama-server": "-fitt, --fit-target MiB0,MiB1\n"}
    )
    assert partial["llama-server"]["fit"] is False
    assert partial["llama-server"]["fit_target"] is True



def test_capability_hash_deterministic():
    caps_a = compat.detect_capabilities({"llama-server": "--moe-cache-mib N"})
    caps_b = compat.detect_capabilities({"llama-server": "--moe-cache-mib N"})
    assert compat.capability_hash(caps_a) == compat.capability_hash(caps_b)
    assert compat.capability_hash(caps_a).startswith("sha256:")


@pytest.mark.skipif(
    not (FIXTURES / "build-rocm" / "meta.json").is_file(),
    reason="captured fixtures missing; run: uv run python scripts/compat.py",
)
def test_fixture_current_build():
    meta = json.loads((FIXTURES / "build-rocm" / "meta.json").read_text())
    caps = json.loads((FIXTURES / "build-rocm" / "capabilities.json").read_text())
    assert meta["layout"] == "bin"
    assert meta["version"] == {"version": "1.2.0-dev", "build": 13385, "commit": "451ada150"}
    assert caps["tools"]["llama-server"]["moe_cache_mib"] is True
    assert caps["capability_hash"] == meta["capability_hash"]
    version_txt = (FIXTURES / "build-rocm" / "version.txt").read_text()
    assert compat.parse_version(version_txt) == meta["version"]


@pytest.mark.skipif(
    not (FIXTURES / "v13180" / "meta.json").is_file(),
    reason="captured fixtures missing; run: uv run python scripts/compat.py",
)
def test_fixture_v13180():
    meta = json.loads((FIXTURES / "v13180" / "meta.json").read_text())
    assert meta["layout"] == "bin"
    assert meta["version"] == {"version": "1.1.1-dev", "build": 13180, "commit": "39e074877"}
    caps = json.loads((FIXTURES / "v13180" / "capabilities.json").read_text())
    assert caps["tools"]["llama-server"]["moe_cache_mib"] is True


@pytest.mark.skipif(
    not (FIXTURES / "b11223" / "meta.json").is_file(),
    reason="captured fixtures missing; run: uv run python scripts/compat.py",
)
def test_fixture_b11223_version_unsupported():
    meta = json.loads((FIXTURES / "b11223" / "meta.json").read_text())
    caps = json.loads((FIXTURES / "b11223" / "capabilities.json").read_text())
    assert meta["layout"] == "flat"
    assert meta["version"] is None
    assert meta["invocations"]["version"]["exit_code"] == 1
    assert not meta["invocations"]["version"]["ok"]
    assert caps["tools"]["llama-server"]["moe_cache_mib"] is False


@pytest.mark.skipif(
    not (FIXTURES / "b10453-1-g4df29be4f" / "meta.json").is_file(),
    reason="captured fixtures missing; run: uv run python scripts/compat.py",
)
def test_fixture_b10453_moe_cache_absent():
    caps = json.loads(
        (FIXTURES / "b10453-1-g4df29be4f" / "capabilities.json").read_text()
    )
    assert caps["tools"]["llama-server"]["moe_cache_mib"] is False
