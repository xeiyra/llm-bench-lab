# Windows support: steps and results

This records how the app was made to run on Windows and how a local model was then tuned on the same computer. All measurements are from December 2026.

Test computer: Windows 11, Intel i9-13900K, 64 GB RAM, NVIDIA RTX 4080 Super with 16 GB of VRAM.

## Part 1: Windows support

### 1. Record the starting point

| System | Result before any change |
|---|---|
| Linux (Docker, Python 3.12) | 556 tests passed |
| Windows (Python 3.14) | Most test files could not be imported, because `fcntl` exists only on Linux |

### 2. Put the system differences in one place

[`src/lbl/core/hostos.py`](../src/lbl/core/hostos.py) holds most of what differs. Linux keeps the calls it had.

| Need | Linux | Windows |
|---|---|---|
| Lock on the graphics card | `flock` | `msvcrt.locking` |
| Stop a program and its children | Signal to the process group | Ctrl+Break, then end the process tree |
| Memory and process details | `/proc` | `psutil` and the registry |
| Commands to copy | POSIX shell quoting | PowerShell quoting |
| Program names | `llama-server` | `llama-server.exe` |

On Windows, `os.kill(pid, 0)` sends Ctrl+C instead of checking whether a program is alive. Only `hostos.py` may call `os.kill`, and a test enforces that.

### 3. Read NVIDIA cards

[`src/lbl/core/nvml.py`](../src/lbl/core/nvml.py) reads memory, load, temperature, power and clocks through NVIDIA's NVML library. An AMD card is still used first when there is one. The readings agreed with `nvidia-smi`, except that used memory was about 330 MiB higher, apparently because it includes memory reserved by the driver.

### 4. Add the Windows scripts

`install.ps1`, `start.ps1` and `uninstall.ps1` match the shell scripts. The checks that were inside `install.sh` moved to [`src/lbl/install_checks.py`](../src/lbl/install_checks.py), so both installers share them. In tests, `install.sh` still wrote the same `config.toml` as before.

### 5. Test both systems

| System | Result after the change |
|---|---|
| Linux (Docker, Python 3.12) | 576 passed, 8 skipped, 0 failed |
| Windows (Python 3.14) | 577 passed, 7 skipped, 0 failed |

Lint passed on both, and the import graph has no cycles. CI has a new Windows job next to the unchanged Linux one.

Installing, starting, stopping with Ctrl+C and uninstalling were also tried on Windows in a scratch copy, with stand-in llama.cpp programs.

### Not tested yet

- A full measurement by this app on Windows with a real model
- The new Windows job on GitHub
- NVIDIA readings on Linux
- AMD and Intel cards on Windows
- A real llama-swap on Windows

## Part 2: Tuning Qwen3.6-35B-A3B for code

These tests used LM Studio and its llama.cpp engine (2.23.1) directly, not this app. The model file was Unsloth's `UD-Q4_K_XL`, 20.8 GiB.

### 1. Make the models visible

- LM Studio must point to the folder that holds the publisher folders.
- Each model file needs a folder of its own. This app treats a folder that holds a `.gguf` file as one model and does not look below it, so two loose files hid eight other models.

### 2. Check the chat template

The model file already contains its chat template, including tool calls and a switch for thinking. No separate template is needed.

### 3. Find the memory problem

LM Studio's first load filled the VRAM and pushed another 5.8 GiB into shared memory, which is system RAM the card reaches slowly. Two short PR reviews did not finish in 100 and 75 seconds.

This is a mixture-of-experts model, so the better split keeps every layer on the card and moves only some of the expert weights to system RAM (`--n-cpu-moe`).

### 4. Compare the settings

Each row is one run: read about 7,900 tokens of code, then write 200 tokens. All layers were on the card and flash attention was on.

| Context | Layers with experts in RAM | KV cache | Batch | Threads | Reads (tok/s) | Writes (tok/s) | Free VRAM |
|---|---|---|---|---|---|---|---|
| 131,072 | 26 | `f16` | default | 8 | 473 | 56.4 | 1,440 MiB |
| 131,072 | 22 | `f16` | default | 8 | 479 | 55.5 | 453 MiB |
| 131,072 | 22 | `q8_0` | default | 8 | 546 | 63.2 | 1,580 MiB |
| **131,072** | **24** | **`q8_0`** | **2,048** | **8** | **1,181** | **57.7** | **1,982 MiB** |
| 65,536 | 21 | `q8_0` | 2,048 | 8 | 1,291 | 60.6 | 1,602 MiB |
| 131,072 | 24 | `q8_0` | 2,048 | 12 | 1,191 | 54.6 | 1,923 MiB |

- **Batch 2,048** more than doubled reading speed. This matters most for code, where the prompt is long.
- **KV cache `q8_0`** freed about 1.1 GiB compared with `f16`.
- **More threads** did not help.
- **Half the context** gained little, so 131,072 was kept. Qwen advises at least 128K for this model.

Writing speeds within a few tokens per second of each other should be treated as equal, because each setting ran once.

### 5. Test the answers

Two tasks were used: review a small diff with three planted bugs, and write a duration parser that is then checked by 19 hidden tests. The answers were generated several at a time, so these runs say nothing about speed.

| Task | Thinking | Result |
|---|---|---|
| PR review | Off | Found all 3 bugs (1 run) |
| PR review | On | Found all 3 bugs (1 run) |
| Write code | Off | 17, 10, 17 and 17 of 19 tests passed |
| Write code | On, no limit | No answer after 5,000 tokens (1 run) |
| Write code | On, limited to 2,500 tokens | 15, 17 and 19 of 19 tests passed |

- Without a limit, the model found a working solution early and then kept rechecking it. `--reasoning-budget` stops that and makes it answer.
- Only one of the eight coding runs was fully correct. Run tests on any code it writes.
- The review diff was short and its bugs were well known, so it does not show how the model does on a real pull request.

### 6. Final settings

| Setting | Value |
|---|---|
| Context | 131,072 |
| Layers on the card | All 40 |
| Layers with experts in RAM | 24 (0.6 in LM Studio's settings file) |
| KV cache | `q8_0` for both K and V |
| Batch and micro-batch | 2,048 |
| Threads | 8 (not set in LM Studio) |

Loaded in LM Studio with these settings, the model wrote 58 tokens per second and took 2.6 seconds to read a 3,007-token prompt.

Sampling values from the model card:

| Use | Thinking | Temperature | Top P | Top K | Min P | Presence penalty |
|---|---|---|---|---|---|---|
| Writing code | On | 0.6 | 0.95 | 20 | 0 | 0 |
| Quick PR review | Off | 0.7 | 0.8 | 20 | 0 | 1.5 |

No thinking limit was found in the LM Studio version used. To have one, run llama.cpp directly:

```powershell
.\llama-server.exe -m "MODEL.gguf" -c 131072 -ngl 99 --n-cpu-moe 24 -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 2048 -t 8 -np 1 --jinja --reasoning-budget 2500 --reasoning-budget-message "I have thought enough. I will now give the final answer." --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0 --host 127.0.0.1 --port 8080
```

Other programs using VRAM change what fits. If the card runs out, raise `--n-cpu-moe`.

## Sources

- [Qwen3.6-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B): sampling values and context advice
- [Unsloth's Qwen3.6 guide](https://unsloth.ai/docs/models/qwen3.6): local settings and thinking options
- [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases): Windows programs, including `llama-bench`, which this app needs
