# llm-bench-lab

Local llama.cpp throughput/VRAM/RAM benchmark and optimization lab: FastAPI + Jinja2/htmx + Plotly.js, SQLite (WAL), Optuna. One package at `src/lbl` (hatchling), flat `tests/`, uv-managed environment. `local/SPEC.md` is the design source of truth — code docstrings cite it as `SPEC §x.y`. The app is single-process by hard constraint (SPEC §2.1).

## Commands

Run everything from the repo root.

- Install: `uv sync`
- Run app (long-running): `uv run uvicorn lbl.main:app --port 8310` — exactly ONE worker; the app refuses `--workers > 1` / `WEB_CONCURRENCY > 1` (`main.py` `assert_single_worker`). Before starting, check whether an instance is already live (`data/app.pid`, port 8310): never run a second instance beside a live one, and never kill the live one.
- Test all: `uv run pytest -q` · one file: `uv run pytest tests/test_db.py -q` · one test: `uv run pytest tests/test_db.py::test_bootstrap_sets_user_version -q`
- Lint: `uv run ruff check src tests`
- Merge gate — CI on push and pull request (`.github/workflows/ci.yml`): `uv sync` → `uv run ruff check src tests` → `uv run pytest -q`. No typecheck or format step exists. Ruff enforces E4/E7/E9/F plus import sorting (I); `line-length = 100` is set but E501 is not selected, so line length never fails CI.
- Import-graph check — run after any import change and read the output: `uv run python scripts/verify_cycles.py`. Expect `SCCs >1 node: NONE (graph is a DAG)` and no `optimizer -> runner` or `services -> runner` edges; `runner -> optimizer` edges are legal. The script prints only — it exits 0 either way, so the output is the check.
- Codegen (side effects): `uv run python scripts/compat.py` regenerates `local/llamacpp-compat.md` and `tests/fixtures/builds/` from the local llama.cpp build dirs. It runs only `--version`/`--help`/`--list-devices` and never loads a model. Re-running is safe, but device free-VRAM numbers drift with machine state, so tracked outputs may diff.

## Project map

- `src/lbl/` — app package: `main.py` (factory + single-worker guard), `config.py` (loader), plus top-level shared modules: `pins.py`/`taxonomy.py` (dependency-free constant leaves), `llamacpp.py` (all flag spellings), `gate.py` (config-gate assembly point), `placement.py`, `ranking.py`, `validity.py`, `gguf.py`.
- `src/lbl/core/` — parsers and inventory shared across packages without cycles: `capability.py`, `model_facts.py`, `meminfo.py`.
- `src/lbl/api/` — JSON routers, one module per resource, all registered in `api/__init__.py`.
- `src/lbl/services/` — business logic shared by `api/` and `ui/`; no runner/queue/telemetry here.
- `src/lbl/runner/` — queue, local runner, `lifecycle.py` (benchmark-module registry), `gpu_lock.py`, `telemetry.py`, `failure.py`, `triallog.py`.
- `src/lbl/optimizer/` — parameter space, grid/random strategies, Bayesian (Optuna), Pareto, staged pruning.
- `src/lbl/benchmarks/` — measurement modules (`server_latency.py`, `concurrency.py`) plus `ModuleOutcome` and measurement-row helpers.
- `src/lbl/db/` — thin SQLite repository (`repo.py`) and `migrations/NNN_*.sql` steps.
- `src/lbl/ui/` — render-only Jinja routes and `templates/`. `src/lbl/presets/` — starter presets shipped as package data. `src/lbl/static/` — theme CSS and vendored htmx/plotly.
- `tests/` — flat pytest suite; `fakes.py` and `m2_support.py` are test doubles; `fixtures/builds/` is captured llama.cpp output (tracked, generated).
- `scripts/compat.py` — stdlib-only CLI over `core/capability.py`.
- `local/` — private, ignored by git, so it exists only on the owner's computer. Anything that names a computer, person, path or address goes there or in `NOTES.md`; everything else in this repository is public. Milestone briefs (`plan-m0..m5.md`), the completed architecture audit (`audit/`), runbooks; `llamacpp-compat.md` is generated.
- `data/` — runtime state (SQLite DBs, artifacts, `gpu.lock`, `app.pid`); gitignored; holds live-experiment data, and experiment 33 is explicitly out of scope (`local/audit/simplify-review-2026-12-19.md`).
- `config.toml` — repo config; `LBL_*` env vars override it. README carries the full key table.

## Conventions

- Business logic lives in `src/lbl/services/`; `api/` and `ui/` only route and render (SPEC §2.3), and every UI action has an API equivalent.
- Read config only through `src/lbl/config.py` (`load_config`): `LBL_*` env beats `config.toml`, which beats defaults. A new key goes into the `Config` model and a row in the README table. Secrets are env-only (`LBL_API_TOKEN`); an `api_token` key in `config.toml` is ignored (pinned by `tests/test_config.py`).
- Config gating assembles in one place — `src/lbl/gate.py` — shared by the runner queue, the Bayesian ask loop and the experiment review; each site keeps only its post-gate behavior.
- Cross-package shared logic goes in dependency-free leaves (`pins.py`, `taxonomy.py`) or `src/lbl/core/`, never in a package that would close an import cycle. Exemplar: `core/model_facts.py`.
- Trial stage, failure-reason and status lists are the closed taxonomy in `src/lbl/taxonomy.py`; derived subsets are computed, never hand-copied.
- llama.cpp flag spellings, value types and defaults come from `src/lbl/llamacpp.py` and `CANONICAL_FLAGS` in `core/capability.py`; verify against `tests/fixtures/builds/`, never from memory (SPEC §0.4: no guessing).
- Validity rules live in the registry in `src/lbl/validity.py`; a rule-set change bumps `RULE_SET_VERSION` and updates the pins in `tests/test_validity.py`.
- Docstrings cite `SPEC §x.y` / plan / audit items and name the real homes of shared code; when code moves, update those citations.
- Charts are fed by `/api/charts/*` JSON (library-neutral series); templates pass the URL to one JS draw function (SPEC §2.3 frontend swappability).

## Adding a benchmark module (SPEC §5.8 checklist)

1. Create `src/lbl/benchmarks/<name>.py` with `async def run(client, port, config) -> ModuleOutcome` — shape: `benchmarks/server_latency.py`.
2. Add the name to `SERVER_MODULE_ORDER` in `src/lbl/benchmarks/__init__.py`; `runner/lifecycle.py` derives its registry from that order, so a name without its submodule fails at import, loudly.
3. Add the module's metric names to `MODULE_METRICS` in `src/lbl/optimizer/pruning.py` — the key set must equal `benchmarks.MODULE_NAMES`; `tests/test_modules.py` pins the seam.
4. Gate: `uv run ruff check src tests` + `uv run pytest -q`.

## Adding a migration

1. Add `src/lbl/db/migrations/NNN_<name>.sql` with the next number. `bootstrap` applies only steps newer than `PRAGMA user_version`, so an edit to an already-applied step never runs on existing databases — schema changes always land as a new step.
2. Keep repository access in `src/lbl/db/repo.py`; extend `tests/test_db.py` for bootstrap and schema.

## Adding an API endpoint

1. Put the handler in `src/lbl/api/<resource>.py` with its own `APIRouter`; business logic in `src/lbl/services/` — exemplar pair: `api/experiments.py` and `services/experiments.py`.
2. Register it: import and `router.include_router(...)` in `src/lbl/api/__init__.py`.
3. Test through the app with `TestClient(create_app(config))` — exemplar: `tests/test_modules.py` `make_client`.

## Testing

- The suite is offline and must stay that way: no real model, no GPU, no live engine, no network. Use `tests/fakes.py` (synthesized GGUFs, stub binaries), `tests/m2_support.py` helpers, and the injectable `proc_root`/`sysfs_root`/`data_dir` config keys.
- `tests/conftest.py` strips ambient `LBL_*` env vars from every test, so tests never see host config.
- Tests are flat `tests/test_<topic>.py`.
- Prove a new test can fail: deliberately break the production path, watch the test go red, restore, watch it go green (`local/audit/fix-plan.md` ground rule).
- Green before a change is done: `uv run ruff check src tests` + `uv run pytest -q`, both exit 0 — the pair CI runs.
- `tests/fixtures/builds/` is generated: regenerate with `scripts/compat.py`, never hand-edit.

## Boundaries

- Always: run the CI pair (`uv run ruff check src tests`, `uv run pytest -q`) before calling a change done; run `scripts/verify_cycles.py` after any import change and confirm the DAG output — CI does not run it.
- Always: treat `local/SPEC.md` as the design reference; when code and SPEC disagree, report the discrepancy rather than silently editing either (`local/plan-m0.md`).
- Ask first: changes to SPEC-recorded design decisions or audit-settled decisions (`local/audit/fix-plan.md`); anything touching `data/` contents, the live app, or regenerating tracked generated files whose numbers drift with machine state.
- Never: run more than one uvicorn worker, or a second app instance beside a live one — the GPU file lock, in-process telemetry/SSE buffers and SQLite write patterns assume a single process (SPEC §2.1; `main.py` refuses to start).
- Never: load a real model or use the GPU — no `llama-server`/`llama-bench`/`llama-perplexity` with a model; only the read-only `--version`/`--help`/`--list-devices` and GGUF header reads (SPEC §0.4). Hardware acceptance checks are a separate, user-gated phase (`local/live-pass-runbook.md`).
- Never: kill or restart processes you did not start — the resident llama-server, llama-swap, and any live lbl instance (`data/app.pid`); pidfile cleanup unlinks stale entries and never acts on foreign processes (`runner/gpu_lock.py`).
- Never: commit `data/` or any `*.db`, or write secrets into tracked files — runtime state is gitignored and `LBL_API_TOKEN` is env-only.
- Never: bind outside `127.0.0.1` without `LBL_API_TOKEN` set — `create_app` refuses to start (fail-fast), and every included route (API, UI, SSE, recovery) then requires an `Authorization: Bearer <token>` header compared in constant time; the loopback default stays auth-free even when a token is set (SPEC §9.1, audit D1; `tests/test_auth.py`).
- Never: hand-edit `local/llamacpp-compat.md`, `tests/fixtures/builds/`, or `src/lbl/static/vendor/*` — the first two are regenerated by `scripts/compat.py`; vendored assets are pinned downloads whose sha256 lives in README.md.
- Never: import `lbl.runner` from `optimizer/`, or `lbl.services` from `runner/` — runner already imports optimizer (pruning/Bayesian), and the runner↔services inversion was deliberately dissolved (audit S7); the reverse edge closes a cycle. `scripts/verify_cycles.py` shows it.
- Never: record a full process environment in trial logs — the env snapshot is an allowlist (`src/lbl/llamacpp.py`, SPEC §5.4 step 2).

## Git and pull requests

- One commit per logical unit (`local/audit/fix-plan.md`). Subject imperative; when the change implements a numbered audit or plan item, append its tag — e.g. `(S11d)`. Bodies record the finding and the decision, citing SPEC § or audit items.
- CI runs on push and pull request; there are no PR templates or extra checks in the tree.

## Further reading

- [local/SPEC.md](local/SPEC.md) — design source of truth: §0.4 agent rules, §2.1 single process, §5.4 lifecycle, §5.8 module checklist, §10 configuration, §12 testing.
- [README.md](README.md) — endpoint list, full config-key table, vendored-asset hashes.
- [local/](local/) — `local/plan-m0..m5.md` milestone briefs; `local/audit/` (completed fix plan); `local/measurement-tolerances.md`; `local/live-pass-runbook.md`.
