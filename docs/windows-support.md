# Windows support: steps and results

This records how the app was made to run on Windows and what was tested, in December 2026 and January 2027.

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

## 8. Run a Full search

In January 2027, a Full search with the same model, context and llama.cpp build: 22 runs completed, 0 failed, in 37 minutes. All 4,007 graphics card readings had memory and power.

| Result | Starting settings (fallback) | Settings it chose |
|---|---|---|
| Layers with experts in normal memory (`--n-cpu-moe`) | 25 | 18 |
| Batch (`-b` and `-ub`) | 1024 | 2048 |
| Time per step | 37.6 s | 30.6 s (23% faster) |
| Answer speed | 57.2 tokens/s | 67.9 tokens/s |
| Prompt speed | 696 tokens/s | 1,091 tokens/s |

The search first tried 17 layers, the same starting settings as in step 7. Other programs were using about 1.4 GB more graphics memory than later, so only about 60 MiB stayed free and the step took 33.6 s. The search then fell back to 25 layers. The 23% is compared with that fallback: the result (30.6 s) is about the same as the Quick run in step 7 (30.5 s).

- **Memory limit:** 15 and 16 layers were faster, but left only about 100 and 300 MiB of graphics memory free. The search keeps at least 512 MiB free, so it did not choose them.
- **Other programs matter:** the search did not try 17 layers again after the other programs had freed that memory. Close them before measuring.

## 9. Use a real llama-swap

Tested with llama-swap v288 for Windows and the same model:

| Test | Result |
|---|---|
| llama-swap starts the model from a config with a macro and paths with spaces | Loaded and answered |
| Measure while llama-swap has the model loaded | Refused, and llama-swap kept running |
| Measure while llama-swap is idle | Refused, and llama-swap kept running |
| Press **Try again** after stopping llama-swap | Measuring started |
| **Improve what I run now** (Quick) | 5 runs completed, 0 failed; it advised keeping the entry |
| Entry the Full search suggested | llama-swap accepted it, loaded the model and answered |
| Existing entry with two settings changed by the app's code | llama-swap accepted it, loaded the model and answered |

The Quick run of **Improve what I run now** only measured the entry's own settings, because this model has no MTP. Step 10 is the Full run.

## 10. Improve a llama-swap entry with a Full run

The same entry as in step 9, this time with Full: 19 runs completed, 0 failed, in 30 minutes. All 3,284 graphics card readings had memory and power. The app advised switching.

| Result | Entry before | Entry it suggested |
|---|---|---|
| Layers with experts in normal memory (`--n-cpu-moe`) | 24 | 18 |
| Time per step | 33.6 s | 29.1 s (15% faster) |
| Answer speed | 62.5 tokens/s | 71.6 tokens/s |
| Prompt speed | 901 tokens/s | 1,103 tokens/s |

- **Only one setting changed.** Batch 2048 was already in the entry and stayed the fastest. The rest of the entry was kept, and its macro was written out.
- **Memory limit:** 17 layers took 28.4 s per step but left about 440 MiB of graphics memory free, below the 512 MiB the app keeps.
- **Quick and Full disagree here.** In step 9, Quick advised keeping this same entry, because it had nothing else to compare it with. For a model without MTP, use Full.

llama-swap accepted the entry copied from the results page, loaded the model and answered.

Steps 8 to 10 needed no changes to the code.

## Not tested yet

- NVIDIA readings on Linux
- AMD and Intel cards on Windows
