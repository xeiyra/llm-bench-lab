-- 001_initial.sql — Phase-1 schema (SPEC §4 minimum columns; JSON for flexible parts).
-- No Phase-2 tables here (corpora/kl_baselines/eval_*/judge_*/calibration_* arrive in M6/M7).

CREATE TABLE IF NOT EXISTS machines (
    id INTEGER PRIMARY KEY,
    hostname TEXT NOT NULL,
    cpu TEXT,
    cpu_cores INTEGER,
    gpu_name TEXT,
    gpu_pci_id TEXT,
    vram_mb INTEGER,
    ram_mb INTEGER,
    swap_mb INTEGER,
    os TEXT,
    driver_info TEXT NOT NULL DEFAULT '{}',  -- JSON
    captured_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS builds (
    id INTEGER PRIMARY KEY,
    machine_id INTEGER REFERENCES machines(id),
    label TEXT NOT NULL UNIQUE,
    root_dir TEXT NOT NULL,
    bin_dir TEXT NOT NULL,
    lib_dir TEXT NOT NULL,
    server_path TEXT,
    bench_path TEXT,
    perplexity_path TEXT,
    git_commit TEXT,
    backend TEXT,
    version_string TEXT,
    devices TEXT NOT NULL DEFAULT '[]',        -- JSON, --list-devices table
    capabilities TEXT NOT NULL DEFAULT '{}',   -- JSON flag inventory
    capability_hash TEXT,
    build_flags TEXT NOT NULL DEFAULT '{}',    -- JSON
    detected_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    shard_paths TEXT NOT NULL DEFAULT '[]',    -- JSON
    sidecar_files TEXT NOT NULL DEFAULT '[]',  -- JSON [{path, kind, bytes}]
    file_size INTEGER,
    sha256 TEXT,                               -- lazy, cached
    arch TEXT,
    quant TEXT,
    param_count INTEGER,
    is_moe INTEGER,
    n_expert INTEGER,
    n_expert_used INTEGER,
    n_ctx_train INTEGER,
    metadata TEXT NOT NULL DEFAULT '{}',       -- JSON
    added_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    model_ids TEXT NOT NULL DEFAULT '[]',      -- JSON
    build_id INTEGER REFERENCES builds(id),
    space TEXT NOT NULL DEFAULT '{}',          -- JSON parameter space
    strategy TEXT NOT NULL DEFAULT '{}',       -- JSON
    objectives TEXT NOT NULL DEFAULT '[]',     -- JSON
    constraints TEXT NOT NULL DEFAULT '[]',    -- JSON
    modules TEXT NOT NULL DEFAULT '[]',        -- JSON
    repetitions INTEGER NOT NULL DEFAULT 1,
    judge_policy TEXT NOT NULL DEFAULT 'none',
    status TEXT NOT NULL DEFAULT 'created',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id),
    model_id INTEGER REFERENCES models(id),
    config TEXT NOT NULL DEFAULT '{}',         -- JSON canonical config
    config_hash TEXT,
    status TEXT NOT NULL DEFAULT 'queued',     -- queued|starting|warmup|running|completed|failed|cancelled|timeout|pruned
    failure_reason TEXT,
    failure_excerpt TEXT,
    optuna_trial_number INTEGER,
    rerun_of_trial_id INTEGER REFERENCES trials(id),
    stage_reached TEXT,
    started_at TEXT,
    finished_at TEXT,
    command_lines TEXT NOT NULL DEFAULT '[]',  -- JSON
    env_snapshot TEXT NOT NULL DEFAULT '{}',   -- JSON, allowlisted
    server_log_path TEXT
);

CREATE TABLE IF NOT EXISTS measurements (
    id INTEGER PRIMARY KEY,
    trial_id INTEGER NOT NULL REFERENCES trials(id),
    module TEXT NOT NULL,
    metric TEXT NOT NULL,
    context_depth INTEGER,
    concurrency INTEGER,
    unit TEXT,
    samples TEXT NOT NULL DEFAULT '[]',        -- JSON raw or aggregate
    samples_source TEXT NOT NULL DEFAULT 'aggregate',  -- raw|aggregate
    n INTEGER,
    mean REAL,
    median REAL,
    stddev REAL,
    "min" REAL,
    "max" REAL,
    tags TEXT NOT NULL DEFAULT '{}'            -- JSON
);

CREATE INDEX IF NOT EXISTS idx_measurements_trial_module_metric
    ON measurements(trial_id, module, metric);
CREATE INDEX IF NOT EXISTS idx_measurements_module_metric
    ON measurements(module, metric);

CREATE TABLE IF NOT EXISTS resource_samples (
    id INTEGER PRIMARY KEY,
    trial_id INTEGER NOT NULL REFERENCES trials(id),
    t_offset_ms INTEGER NOT NULL,
    phase TEXT,
    vram_used_mb REAL,
    vram_free_mb REAL,
    ram_available_mb REAL,
    child_rss_mb REAL,
    child_swap_mb REAL,
    gpu_util_pct REAL,
    gpu_clock_mhz REAL,
    mem_clock_mhz REAL,
    power_w REAL,
    temp_edge_c REAL,
    temp_junction_c REAL,
    fan_rpm REAL
);

CREATE INDEX IF NOT EXISTS idx_resource_samples_trial ON resource_samples(trial_id);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL DEFAULT '{}'           -- JSON
);
