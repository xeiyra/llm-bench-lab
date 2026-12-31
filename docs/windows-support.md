# Windows support: steps and results

This records how the app was made to run on Windows and what was tested, in December 2026.

Test computer: Windows 11, Intel i9-13900K, 64 GB RAM, NVIDIA RTX 4080 Super with 16 GB of VRAM.

## 1. Record the starting point

| System | Result before any change |
|---|---|
| Linux (Docker, Python 3.12) | 556 tests passed |
| Windows (Python 3.14) | Most test files could not be imported, because `fcntl` exists only on Linux |

## 2. Put the system differences in one place

[`src/lbl/core/hostos.py`](../src/lbl/core/hostos.py) holds most of what differs. Linux keeps the calls it had.

| Need | Linux | Windows |
|---|---|---|
| Lock on the graphics card | `flock` | `msvcrt.locking` |
| Stop a program and its children | Signal to the process group | Ctrl+Break, then end the process tree |
| Memory and process details | `/proc` | `psutil` and the registry |
| Commands to copy | POSIX shell quoting | PowerShell quoting |
| Program names | `llama-server` | `llama-server.exe` |

On Windows, `os.kill(pid, 0)` sends Ctrl+C instead of checking whether a program is alive. Only `hostos.py` may call `os.kill`, and a test enforces that.

## 3. Read NVIDIA cards

[`src/lbl/core/nvml.py`](../src/lbl/core/nvml.py) reads memory, load, temperature, power and clocks through NVIDIA's NVML library. On Linux, an AMD card is still read as before when there is no NVIDIA card. The readings agreed with `nvidia-smi`, except that used memory was about 330 MiB higher, apparently because it includes memory reserved by the driver.

## 4. Add the Windows scripts

`install.ps1`, `start.ps1` and `uninstall.ps1` match the shell scripts. The checks that were inside `install.sh` moved to [`src/lbl/install_checks.py`](../src/lbl/install_checks.py), so both installers share them. In tests, `install.sh` still wrote the same `config.toml` as before.

## 5. Test both systems

| System | Result |
|---|---|
| Linux (Docker, Python 3.12) | 576 passed, 8 skipped, 0 failed, before the fixes in step 6 |
| Windows (Python 3.14) | 579 passed, 7 skipped, 0 failed, with the fixes in step 6 |

Lint passed on both, and the import graph has no cycles. CI has a new Windows job next to the unchanged Linux one.

Installing, starting, stopping with Ctrl+C and uninstalling were also tried on Windows in a scratch copy, with stand-in llama.cpp programs.

## 6. Fix what the first run on GitHub found

Three tests failed in the Windows job although they had not failed on the test computer. They need links between files, which that Windows account may not create, so they had been skipped there.

- Two build folders named after PCI addresses, such as `0000:03:00.0`. Windows does not allow colons in names, so they now run on Linux only.
- One found a bug. The checksum of a linked model file was looked up with `\` in its path, but `SHA256SUMS` uses `/`.

A link to a file on another drive would also have stopped the model scan. Both bugs are fixed, with tests that need no links.

## 7. Measure a real model

A Quick search with Qwen3.6-35B-A3B (`UD-Q4_K_XL`, 20.8 GiB) and a context of 16,384, using a llama.cpp CUDA build from August 2026 (build 10641):

| Result | Value |
|---|---|
| Runs | 5 completed, 0 failed, in 7.5 minutes |
| Time per step | 30.5 s (the runs differed by about 0.2%) |
| Answer speed | 69.6 tokens/s |
| Prompt speed | 935 tokens/s |
| Graphics card readings | 837, all with memory and power |

The server was started and stopped for each run, and none was left running.

All five runs used the starting settings. For this model, Quick has nothing else to try: it only compares MTP settings, and this model file has no MTP. The run shows that the parts work together on Windows, not that these settings are the fastest.

## Not tested yet

- A Full search on Windows, which compares different settings
- NVIDIA readings on Linux
- AMD and Intel cards on Windows
- A real llama-swap on Windows
