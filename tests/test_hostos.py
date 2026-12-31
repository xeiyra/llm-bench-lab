"""What differs between Linux and Windows (core/hostos.py, core/nvml.py).

What is written (commands, quoting, file names) is tested for Windows on every
system. How processes are stopped and what the system reports can only be
tested where it runs: those tests are marked ``windows_only``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

import lbl.main as main_module
from lbl import llamacpp
from lbl.core import capability, hostos, meminfo, nvml
from lbl.main import SingleWorkerRefused
from lbl.runner import telemetry
from lbl.runner.lifecycle import terminate_group
from lbl.runner.preflight import detect_holders, scan_processes
from lbl.services import machine, simple
from lbl.services.builds import detect_backend
from lbl.services.export import export_trial, extension_for
from lbl.services.llamaswap import quote, split_command

windows_only = pytest.mark.skipif(os.name != "nt", reason="needs Windows")

SERVER = r"C:\Program Files\llama.cpp\llama-server.exe"
MODEL = r"D:\AI Models\it's here\model.gguf"


# ----------------------------------------------------------- what is written

def test_commands_are_written_for_powershell(windows_commands):
    line = llamacpp.shell_command([SERVER, "-m", MODEL, "-c", 4096, "-ot", "a,b"])
    assert line == (r"& 'C:\Program Files\llama.cpp\llama-server.exe' "
                    r"-m 'D:\AI Models\it''s here\model.gguf' -c 4096 -ot 'a,b'")
    # A program without special characters needs no "&".
    assert llamacpp.shell_command([r"C:\x\llama-server.exe", "-fa"]) == r"C:\x\llama-server.exe -fa"


def test_long_commands_continue_with_a_backtick(windows_commands):
    text = simple._shell([SERVER, "-m", MODEL, "--port", "8080"])
    assert text.startswith("& 'C:")
    assert text.count(" `\n  ") == 2 and "\\\n" not in text


def test_export_for_powershell_has_no_library_path(windows_commands):
    trial = {"id": 7, "experiment_id": 3, "config": {"n_ctx": 4096}, "env_snapshot": {}}
    build = {"label": "b", "git_commit": "abc", "lib_dir": r"C:\x", "server_path": SERVER}
    shell = export_trial(trial, build, {"shard_paths": [MODEL]}, [], fmt="shell")["content"]
    env = export_trial(trial, build, None, [], fmt="env")["content"]
    assert "LD_LIBRARY_PATH" not in shell + env
    assert shell.splitlines()[-1].startswith("& 'C:")
    assert extension_for("shell") == "ps1"


def test_a_child_gets_what_windows_programs_need_but_it_is_not_recorded(windows_commands):
    environ = {"PATH": r"C:\Windows", "SYSTEMROOT": r"C:\Windows", "TEMP": r"C:\t",
               "SECRET_TOKEN": "no", "GGML_X": "1"}
    assert llamacpp.exec_env(environ, lib_dir=r"C:\x") == {
        k: v for k, v in environ.items() if k != "SECRET_TOKEN"}
    assert llamacpp.capture_env(environ, lib_dir=r"C:\x") == {"GGML_X": "1"}


@pytest.mark.parametrize("text, tokens", [
    (r"C:\llama\llama-server.exe -m D:\m\a.gguf", [r"C:\llama\llama-server.exe", "-m", r"D:\m\a.gguf"]),
    (r'"C:\Program Files\x.exe" -c 4096', [r"C:\Program Files\x.exe", "-c", "4096"]),
    ("a\n  b\tc", ["a", "b", "c"]),
    (r"--alias 'x y'", ["--alias", "'x", "y'"]),  # single quotes do not group
    (r'"a\"b" "c\\" d\\e', ['a"b', "c\\", r"d\\e"]),
    ('x "" y', ["x", "", "y"]),
])
def test_llamaswap_commands_are_split_by_windows_rules(windows_commands, text, tokens):
    assert hostos.split_command_line(text) == tokens
    assert hostos.split_command_line(" ".join(quote(t) for t in tokens)) == tokens


def test_an_unclosed_quote_is_an_error_on_both_systems(monkeypatch):
    for windows in (False, True):
        monkeypatch.setattr(hostos, "IS_WINDOWS", windows)
        with pytest.raises(ValueError):
            split_command('llama-server -m "a')


def test_windows_builds_are_found(windows_commands, tmp_path):
    flat, studio = tmp_path / "flat", tmp_path / "checkout" / "build"
    release = studio / "bin" / "Release"
    for folder in (flat, release):
        folder.mkdir(parents=True)
        (folder / "llama-server.exe").write_text("")
        (folder / "ggml-base.dll").write_text("")
        (folder / "ggml-cuda.dll").write_text("")
    assert capability.detect_layout(flat) == ("flat", flat, flat)
    assert capability.detect_layout(studio) == ("bin", release, release)
    assert capability.detect_layout(tmp_path) is None
    assert detect_backend(flat, flat) == "cuda"


def test_holders_are_told_by_name_when_there_is_one():
    # A Windows path has spaces, so its first word is not the program.
    procs = [{"pid": 1, "name": "llama-server", "cmdline": SERVER + " -m x"},
             {"pid": 2, "name": "llama-swap", "cmdline": "llama-swap"}]
    assert {o["pid"]: o["kind"] for o in detect_holders(procs)} == {
        1: "llama-server", 2: "llama-swap"}


@pytest.mark.parametrize("path", [SERVER, "/opt/bin/llama-server", "LLAMA-SERVER.EXE"])
def test_program_name(path):
    if "\\" in path and os.name != "nt":
        pytest.skip("a Windows path")
    assert hostos.program_name(path).lower() == "llama-server"


# ------------------------------------------------------------------- NVIDIA

class FakeNvml:
    """The driver library with two cards; ``broken`` calls report an error."""

    def __init__(self, broken=()):
        self.broken = broken

    def __getattr__(self, name):
        if name in self.broken:
            return lambda *args: 3
        return lambda *args: getattr(FakeNvml, "_" + name)(self, *args)

    def _nvmlInit_v2(self):
        return 0

    def _nvmlDeviceGetCount_v2(self, count):
        count._obj.value = 2
        return 0

    def _nvmlDeviceGetHandleByIndex_v2(self, index, handle):
        handle._obj.value = index + 1
        return 0

    def _nvmlDeviceGetMemoryInfo(self, handle, memory):
        total = (4 if handle.value == 1 else 16) * 1024 ** 3
        memory._obj.total, memory._obj.used, memory._obj.free = total, 1024 ** 3, total - 1024 ** 3
        return 0

    def _nvmlDeviceGetUtilizationRates(self, handle, busy):
        busy._obj.gpu = 37
        return 0

    def _nvmlDeviceGetPowerUsage(self, handle, value):
        value._obj.value = 250500
        return 0

    def _nvmlDeviceGetClockInfo(self, handle, kind, value):
        value._obj.value = {0: 2500, 2: 11500}[kind]
        return 0

    def _nvmlDeviceGetTemperature(self, handle, kind, value):
        value._obj.value = 61
        return 0

    def _nvmlDeviceGetName(self, handle, buffer, size):
        buffer.value = b"NVIDIA Example"
        return 0

    def _nvmlDeviceGetPciInfo_v3(self, handle, pci):
        pci._obj.bus, pci._obj.pci_device_id = 1, 0x270210DE
        return 0


def _fake_driver(monkeypatch, library):
    def load(*args, **kwargs):
        if library is None:
            raise OSError("no driver")
        return library
    monkeypatch.setattr(nvml.ctypes, "WinDLL" if os.name == "nt" else "CDLL", load)


def test_nvidia_readings_come_from_the_largest_card(monkeypatch):
    _fake_driver(monkeypatch, FakeNvml())
    card = nvml.NvmlCard.open()
    assert card.facts() == {"name": "NVIDIA Example", "pci_id": "0000:01:00.0",
                            "device": "0x2702", "vram_bytes": 16 * 1024 ** 3}
    reading = card.read()
    assert set(reading) == set(telemetry.GPU_FIELDS)
    assert reading["vram_used_mb"] == 1024 and reading["vram_free_mb"] == 15 * 1024
    assert reading["power_w"] == 250.5 and reading["temp_edge_c"] == 61
    assert reading["gpu_clock_mhz"] == 2500 and reading["mem_clock_mhz"] == 11500


def test_a_reading_the_card_does_not_give_is_none(monkeypatch):
    _fake_driver(monkeypatch, FakeNvml(broken=("nvmlDeviceGetPowerUsage",)))
    reading = nvml.NvmlCard.open().read()
    assert reading["power_w"] is None and reading["gpu_util_pct"] == 37


def test_no_nvidia_driver_leaves_the_amd_readings(monkeypatch, tmp_path):
    _fake_driver(monkeypatch, None)
    assert nvml.NvmlCard.open() is None
    monkeypatch.setattr(telemetry.AmdSysfsTelemetry, "_find_device_dir", lambda self: None)
    assert isinstance(telemetry.default_gpu_telemetry(), telemetry.AmdSysfsTelemetry)


def test_an_amd_card_or_an_injected_folder_never_uses_nvidia(monkeypatch, tmp_path):
    _fake_driver(monkeypatch, FakeNvml())
    amd = telemetry.AmdSysfsTelemetry
    assert isinstance(telemetry.default_gpu_telemetry(tmp_path), amd)
    assert isinstance(telemetry.default_gpu_telemetry(device_id="0x73a5"), amd)
    monkeypatch.setattr(amd, "_find_device_dir", lambda self: None)
    assert isinstance(telemetry.default_gpu_telemetry(), nvml.NvmlCard)
    monkeypatch.setattr(amd, "_find_device_dir", lambda self: tmp_path)
    assert isinstance(telemetry.default_gpu_telemetry(), amd)


# ------------------------------------------------------------- Windows itself

@windows_only
def test_windows_reports_memory_processor_and_name():
    mem = meminfo.read_meminfo()
    assert mem["MemTotal"] > mem["MemAvailable"] > 0 and mem["SwapTotal"] >= mem["SwapFree"]
    assert machine.read_cpu_model() and machine.read_distribution().startswith("Windows")


@windows_only
def test_windows_child_memory_has_no_swap_figure():
    rss, swap = telemetry.child_tree_memory(os.getpid())
    assert rss > 1 and swap is None
    sampler = telemetry.TelemetrySampler(
        gpu=nvml.NvmlCard.open() or telemetry.AmdSysfsTelemetry(), ram=telemetry.ProcRamSource(),
        child_mem=telemetry.child_tree_memory)
    sampler.pid = os.getpid()
    sample = sampler.collect()
    assert sample["child_rss_mb"] > 1 and sample["child_swap_mb"] is None


@windows_only
def test_windows_scan_sees_a_foreign_server_but_not_our_own(tmp_path):
    from fakes import write_program

    folder = tmp_path / "with space"
    folder.mkdir()
    program = write_program(folder / "llama-server", "import time\ntime.sleep(60)\n")
    ours = subprocess.Popen([str(program)])
    # Started through another process, so its parent is not this one.
    helper = subprocess.Popen(
        [sys.executable, "-c",
         f"import subprocess, time; p = subprocess.Popen([{str(program)!r}]);"
         "print(p.pid, flush=True); time.sleep(60)"], stdout=subprocess.PIPE, text=True)
    try:
        foreign = int(helper.stdout.readline())
        found = {p["pid"]: p for p in scan_processes()}
        assert foreign in found and ours.pid not in found
        assert "with space" in found[foreign]["cmdline"]
        assert foreign in {o["pid"] for o in detect_holders(list(found.values()))}
    finally:
        for proc in (ours, helper):
            hostos.stop_group(proc.pid, force=True)
            proc.wait(timeout=10)
        helper.stdout.close()


CHILD = """
import signal, subprocess, sys, time
if {stubborn}:
    signal.signal(signal.SIGBREAK, lambda *a: None)
child = subprocess.Popen([sys.executable, "-c", "import signal, time\\n"
    "if {stubborn}: signal.signal(signal.SIGBREAK, lambda *a: None)\\n"
    "print('up', flush=True)\\nwhile True: time.sleep(0.1)"], stdout=subprocess.PIPE)
child.stdout.readline()
print(child.pid, flush=True)
while True: time.sleep(0.1)
"""


@windows_only
@pytest.mark.parametrize("stubborn", [False, True])
def test_windows_stops_a_child_and_what_it_started(stubborn):
    async def main():
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", CHILD.format(stubborn=stubborn),
            stdout=asyncio.subprocess.PIPE, **hostos.new_group_kwargs())
        grandchild = int(await proc.stdout.readline())
        assert hostos.pid_alive(proc.pid) and hostos.pid_alive(grandchild)
        _code, forced = await terminate_group(proc, 1.0)
        return proc.pid, grandchild, forced

    pid, grandchild, forced = asyncio.run(main())
    assert forced is stubborn
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and hostos.pid_alive(grandchild):
        time.sleep(0.05)
    assert not hostos.pid_alive(pid) and not hostos.pid_alive(grandchild)


@windows_only
def test_windows_refusal_ends_only_the_supervisor(monkeypatch):
    killed = []
    monkeypatch.setattr(main_module, "_under_uvicorn_supervisor", lambda: True)
    monkeypatch.setattr(psutil.Process, "kill", lambda self: killed.append(self.pid))
    with pytest.raises(SingleWorkerRefused):
        main_module._refuse_under_supervisor(SingleWorkerRefused("nope"))
    assert killed == [os.getppid()]


@windows_only
def test_windows_powershell_passes_every_argument_on(tmp_path):
    from fakes import write_program

    folder = tmp_path / "with space"
    folder.mkdir()
    program = write_program(folder / "echo-args",
                            "import json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    args = ["-m", MODEL, "a,b", "$env:PATH", "100%", "", '{"k": "v"}', "x;y", "(z)", "`n"]
    done = subprocess.run(
        ["powershell", "-NoProfile", "-Command", hostos.join_command([str(program), *args])],
        capture_output=True, text=True, timeout=60)
    assert json.loads(done.stdout) == [a for a in args if a], done.stderr


def test_no_stray_windows_signals():
    # os.kill(pid, 0) sends Ctrl+C on Windows: only hostos may touch os.kill.
    source = Path(hostos.__file__).parent.parent
    users = [p.name for p in source.rglob("*.py")
             if re.search(r"\bos\.kill", p.read_text(encoding="utf-8")) and p.name != "hostos.py"]
    assert users == []
