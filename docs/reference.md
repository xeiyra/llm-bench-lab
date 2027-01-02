# Reference

FastAPI, Jinja2, htmx and Plotly.js, with SQLite (WAL) for storage and Optuna for the Bayesian search. Python 3.11 or newer.

## Run by hand

```bash
uv sync
uv run uvicorn lbl.main:app --port 8310     # ONE worker only
```

The app refuses to start with more than one uvicorn worker (`--workers > 1` or `WEB_CONCURRENCY > 1`): the GPU file lock, the in-process telemetry and event buffers and the SQLite write patterns assume a single process.

## Pages

- `/` — simple mode: find settings for a model, or see whether anything is faster than what you run now (needs `llamaswap_config`); it ends with a command and a llama-swap entry to copy
- `/ui` — dashboard: machine inventory, queue controls, live trial strip, precondition and recovery banners
- `/ui/builder`, `/ui/experiments/{id}` — build an experiment; its trials, charts and Pareto front
- `/ui/compare?trial_ids=` — trials side by side
- `/ui/models` — model cards: shards, sidecars (kind and size), architecture and quantization, MoE facts, provided hashes
- `/ui/builds` — version, commit, layout, backend and devices of each llama.cpp build
- `/ui/trials/{id}` — config, command lines, environment snapshot, measurements, log tail, cancel
- `/ui/settings` — the values in use and the recovery hook command

## API

Inventory:

- `POST /api/machines`, `GET /api/machines` — capture and list machine snapshots (read-only `/proc`, `/sys`, `lspci`)
- `POST /api/builds/detect` (or `POST /api/builds` with `root_dir`), `GET /api/builds` — detect builds under `engines_dir`; runs only `--version`, `--help` and `--list-devices`
- `POST /api/models/scan` (or `POST /api/models` with `path`), `GET /api/models` — scan model folders, GGUF headers only; sidecars are classified from metadata, not file names
- `POST /api/models/{id}/hash` — sha256: a provided `SHA256SUMS` hash first, computed only when there is none

Queue and trials:

- `GET /api/trials` (filters `experiment_id`, `status`), `GET /api/trials/{id}`, `GET /api/trials/{id}/log`, `POST /api/trials/{id}/cancel`
- `GET /api/queue`, `POST /api/queue/pause`, `POST /api/queue/resume` — pause finishes the current trial; resume clears a pause and a halt
- `GET /api/settings`, `PUT /api/settings` — only `recovery_hook_command` can be changed
- `POST /api/system/recovery` — runs the recovery hook once; exit 0 clears `needs_recovery`; other programs are never touched
- `GET /api/system/status` — machine, queue and lock state
- `GET /api/events` — server-sent events: `trial.status`, `trial.progress`, `trial.log`, `telemetry`, `experiment.status`, `queue.state`, `system.alert`; `?trial_id=` filter, `Last-Event-ID` replay, 15 s heartbeat

Experiments:

- `GET/POST/PATCH /api/experiments`, `DELETE /api/experiments/{id}`
- `POST /api/experiments/simple` — `{question: new|current, model_id | entry, n_ctx, quick, cache_quality, vram_limit_mb, vram_min_mb}`, where the last two are the most graphics memory the model may use and, for `new`, the least it should use, in MiB (leave them out for no limit); creates the experiment and starts the search; 400 with the reason when the choice cannot be measured
- `POST /api/experiments/{id}/start|pause|resume|cancel` — `start` queues one trial per entry in `configs`
- `POST /api/experiments/estimate` — memory estimate for candidate configs, nothing is run
- `GET /api/presets` — the starter presets in `lbl/presets/`
- `GET /api/trials/{id}/export?format=shell|json|env` — the launch command of a trial

Results:

- `GET /api/results` — filters `experiment_id`, `status`, `metric`; ordered by trial id, `?cursor=` is the last trial id returned, `next_cursor` is null on the last page
- `GET /api/compare?trial_ids=1,2,3` — up to 20 trials as columns; a missing measurement is `null`
- `GET /api/export/{trial_id}?format=cmd|json|env` — `cmd` is the same as `shell`
- `POST /api/experiments/{id}/remeasure-top-k` — runs the best trials again
- `GET /api/charts/optimization-history|param-importance|pareto?experiment_id=` — Bayesian charts; `pareto` needs two or more objectives

## Settings

`config.toml` in the working folder (optional) and `LBL_*` environment variables. A variable beats the file, and the file beats the default. `~` is expanded in paths. Secrets come from the environment only: `LBL_API_TOKEN` (bearer token, required when `bind_host` is not `127.0.0.1`). An `api_token` key in `config.toml` is ignored.

| key | env | default |
|---|---|---|
| `bind_host` | `LBL_BIND_HOST` | `127.0.0.1` |
| `bind_port` | `LBL_BIND_PORT`, or `--port` of `start.sh` and `start.ps1` | `8310` |
| `data_dir` | `LBL_DATA_DIR` | `data` |
| `engines_dir` | `LBL_ENGINES_DIR` | `~/llama.cpp` |
| `model_roots` | `LBL_MODEL_ROOTS` (comma list) | `["~/models"]` |
| `default_build` | `LBL_DEFAULT_BUILD` | automatic: the newest build that sees a graphics card |
| `default_devices` | `LBL_DEFAULT_DEVICES` (comma list) | automatic: the build's first graphics card that is not part of the processor |
| `gpu_device_id` | `LBL_GPU_DEVICE_ID` | automatic: the AMD card with the most memory (at least 2 GiB), or the NVIDIA card with the most memory when an NVIDIA card is present. Only an AMD card can be set here |
| `llamaswap_config` | `LBL_LLAMASWAP_CONFIG` | none; only read, never changed |
| `vram_reserve_mb` | `LBL_VRAM_RESERVE_MB` | `512` |
| `ram_reserve_mb` | `LBL_RAM_RESERVE_MB` | `6144` |
| `ram_free_floor_mb` | `LBL_RAM_FREE_FLOOR_MB` | `1024` |
| `ram_swap_delta_mb` | `LBL_RAM_SWAP_DELTA_MB` | `512` |
| `placement_margin_mb` | `LBL_PLACEMENT_MARGIN_MB` | `0`; estimated peaks must fit the budget less this margin |
| `server_start_timeout_s` | `LBL_SERVER_START_TIMEOUT_S` | `300` |
| `server_stop_grace_s` | `LBL_SERVER_STOP_GRACE_S` | `10.0` (between SIGTERM and SIGKILL) |
| `telemetry_interval_hz` | `LBL_TELEMETRY_INTERVAL_HZ` | `2.0` |
| `trial_log_cap_mb` | `LBL_TRIAL_LOG_CAP_MB` | `20` |
| `output_capture_cap_mb` | `LBL_OUTPUT_CAPTURE_CAP_MB` | `2` |
| `proc_root` | `LBL_PROC_ROOT` | `/proc` (replaced in tests) |
| `sysfs_root` | `LBL_SYSFS_ROOT` | `/sys/class/drm` (replaced in tests) |
| `recovery_hook_command` | `LBL_RECOVERY_HOOK_COMMAND` | empty; never run on its own |
| `optuna_n_startup_trials` | `LBL_OPTUNA_N_STARTUP_TRIALS` | `10`; random tries before the model guides |
| `max_failures_fraction` | `LBL_MAX_FAILURES_FRACTION` | `0.2`; share of failed trials that pauses the experiment |
| `optuna_seed` | `LBL_OPTUNA_SEED` | none |

`data/` holds the database, the files of each trial, `gpu.lock` and `app.pid`.

## Graphics cards

llama.cpp decides which cards can be used; the app reads its `--list-devices`. Memory, temperature, power and clock readings come from the AMD driver's files under `/sys/class/drm` (Linux only) or, for NVIDIA cards, from the driver's NVML library (Linux and Windows). There are no readings for other cards, or for AMD cards on Windows. With no readings, a search judges memory by its estimate, and the check that graphics memory was freed after a trial is skipped.

## Tests

```bash
uv run ruff check src tests
uv run pytest -q
```

The tests need no graphics card, model or llama.cpp: they use generated GGUF files, stand-in programs and captured llama.cpp output in `tests/fixtures/builds/`.

`scripts/compat.py` captures that output again from the builds under `engines_dir` (`--engines-dir` or `LBL_ENGINES_DIR`). It runs only `--version`, `--help` and `--list-devices`. The captured text includes the full paths of your computer.

## Vendored frontend files

Served from `/static/vendor/`; no CDN at run time.

| file | version | source | sha256 |
|---|---|---|---|
| htmx | 2.0.4 | `https://unpkg.com/htmx.org@2.0.4/dist/htmx.min.js` | `e209dda5c8235479f3166defc7750e1dbcd5a5c1808b7792fc2e6733768fb447` |
| plotly.js | 2.35.2 | `https://cdn.plot.ly/plotly-2.35.2.min.js` | `6d21266ce1bd7d9e5ab4e115989c70c20de0382fd973a8f26ab58619eba4d603` |

## Layout

```
src/lbl/          the app: config, gate, placement, db/, runner/, services/, api/, ui/, benchmarks/, optimizer/, presets/, static/
scripts/compat.py captures llama.cpp output for the tests
tests/            the test suite, stand-in programs and captured output
```
