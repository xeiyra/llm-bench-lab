"""Build detection service tests: engines-dir scan scope, layout, version,
devices with iGPU flags, capabilities, default-device resolution
(plan-m1 deliverables 2-3, 8; acceptance A2/A4 logic).
"""

from fakes import CPU_MODEL, DEVICE_TABLE_TEXT, make_stub_build
from lbl.core import capability
from lbl.services import machine as machine_module
from lbl.services.builds import (
    annotate_devices,
    detect_backend,
    detect_builds,
    resolve_default_devices,
)


def test_discover_builds_scope(tmp_path):
    engines = tmp_path / "engines"
    make_stub_build(engines / "build-foo", layout="bin")
    make_stub_build(engines / "builds" / "bar", layout="flat")
    make_stub_build(engines / "llama.cpp")  # source dir: skipped
    make_stub_build(engines / "trash" / "old")  # skipped
    (engines / "notabuild").mkdir()  # no llama-server: skipped
    (engines / "bench-results").mkdir()

    roots = capability.discover_builds(engines)
    assert [p.name for p in roots] == ["build-foo", "bar"]


def test_discover_builds_missing_dir(tmp_path):
    assert capability.discover_builds(tmp_path / "absent") == []


def test_detect_builds_bin_layout(tmp_path):
    engines = tmp_path / "engines"
    make_stub_build(engines / "build-foo", layout="bin")

    rows = detect_builds(engines, cpu_model=CPU_MODEL)
    assert len(rows) == 1
    row = rows[0]
    assert row["label"] == "build-foo"
    assert row["build_flags"]["layout"] == "bin"
    assert row["git_commit"] == "451ada150"
    assert row["version_string"] == "1.2.0-dev (build 13385, commit 451ada150)"
    assert row["backend"] == "rocm"
    assert row["capability_hash"].startswith("sha256:")
    assert row["capabilities"]["llama-server"]["moe_cache_mib"] is True
    assert row["capabilities"]["llama-bench"]["moe_cache_mib"] is False

    by_name = {d["device"]: d for d in row["devices"]}
    assert by_name["ROCm0"]["is_igpu"] is False
    assert by_name["ROCm1"]["is_igpu"] is True  # CPU model name match
    assert by_name["Vulkan0"]["is_igpu"] is False
    assert by_name["Vulkan1"]["is_igpu"] is True  # uma: 1
    assert by_name["BLAS"]["is_igpu"] is False
    assert by_name["ROCm0"]["vram_mb"] == 16368


def test_detect_builds_flat_layout(tmp_path):
    engines = tmp_path / "engines"
    make_stub_build(engines / "build-flat", layout="flat", libs=("libggml-blas.so",))

    row = detect_builds(engines, cpu_model="Some CPU")[0]
    assert row["build_flags"]["layout"] == "flat"
    assert row["bin_dir"] == row["lib_dir"] == str(engines / "build-flat")
    assert row["backend"] == "cpu"


def test_detect_builds_server_version_fallback(tmp_path):
    # Old builds: llama-bench --version exits 1 printing help, but their
    # llama-server still reports the version (plan-m1 defect fix).
    engines = tmp_path / "engines"
    make_stub_build(engines / "build-old", version_supported=False,
                    server_version_supported=True)

    row = detect_builds(engines, cpu_model="x")[0]
    assert row["version_string"] == "1.2.0-dev (build 13385, commit 451ada150)"
    assert row["git_commit"] == "451ada150"
    assert row["build_flags"]["version_source"] == "llama-server"
    assert "version_note" not in row["build_flags"]


def test_detect_builds_version_both_fail(tmp_path):
    engines = tmp_path / "engines"
    make_stub_build(engines / "build-old", version_supported=False)

    row = detect_builds(engines, cpu_model="x")[0]
    assert row["version_string"] is None
    assert row["git_commit"] is None
    note = row["build_flags"]["version_note"]
    assert "llama-bench" in note and "llama-server" in note
    assert "exit 1" in note  # both stubs exit 1; recorded, no crash


def test_detect_builds_reads_cpu_model_when_not_given(tmp_path, monkeypatch):
    engines = tmp_path / "engines"
    make_stub_build(engines / "build-foo")
    monkeypatch.setattr(machine_module, "read_cpu_model", lambda: CPU_MODEL)

    row = detect_builds(engines)[0]
    assert {d["device"]: d["is_igpu"] for d in row["devices"]}["ROCm1"] is True


def test_annotate_devices_without_cpu_model():
    # name-based iGPU detection off; the uma signal still works
    devices = annotate_devices(DEVICE_TABLE_TEXT, None)
    by_name = {d["device"]: d["is_igpu"] for d in devices}
    assert by_name["Vulkan1"] is True
    assert by_name["Vulkan0"] is False
    assert by_name["ROCm1"] is False


def test_detect_backend_priority(tmp_path):
    root = tmp_path / "b"
    root.mkdir()
    (root / "libggml-base.so").write_text("")
    assert detect_backend(root, root) is None
    (root / "libggml-blas.so").write_text("")
    assert detect_backend(root, root) == "cpu"
    (root / "libggml-vulkan.so").write_text("")
    assert detect_backend(root, root) == "vulkan"
    (root / "libggml-hip.so").write_text("")
    assert detect_backend(root, root) == "rocm"


def test_resolve_default_devices_excludes_igpu():
    table = [
        {"device": "ROCm0", "is_igpu": False},
        {"device": "ROCm1", "is_igpu": True},
        {"device": "Vulkan0", "is_igpu": False},
        {"device": "Vulkan1", "is_igpu": True},
    ]
    # A4: settings default resolves to ["ROCm0"]; the table still shows both
    # iGPU entries.
    assert resolve_default_devices(["ROCm0"], table) == ["ROCm0"]
    assert resolve_default_devices(["ROCm0", "ROCm1"], table) == ["ROCm0"]
    assert resolve_default_devices(["Vulkan1"], table) == []
    # Nothing configured: the first graphics card, never BLAS or an iGPU.
    cards = [{"device": "BLAS", "vram_mb": 0, "is_igpu": False},
             {"device": "ROCm1", "vram_mb": 15593, "is_igpu": True},
             {"device": "CUDA0", "vram_mb": 24576, "is_igpu": False}]
    assert resolve_default_devices([], cards) == ["CUDA0"]
    assert resolve_default_devices([], cards[:2]) == []
    assert sum(d["is_igpu"] for d in table) == 2