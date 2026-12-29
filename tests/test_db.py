from lbl.db import bootstrap, connect, get_user_version, repo
from lbl.db.repo import create_experiment, insert_trial, list_trials

EXPECTED_TABLES = {
    "machines", "builds", "models", "experiments", "trials",
    "measurements", "resource_samples", "settings",
}

PHASE2_TABLES = {
    "corpora", "kl_baselines", "eval_sets", "eval_set_versions", "eval_items",
    "eval_runs", "eval_item_results", "judges", "judge_runs", "judge_scores",
    "calibration_labels", "calibration_runs",
}


def _table_names(conn):
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {row["name"] for row in rows}


def test_bootstrap_sets_user_version(tmp_path):
    conn = connect(tmp_path / "t.db")
    assert get_user_version(conn) == 0
    version = bootstrap(conn)
    assert version == 7  # 001 + 002 (M1) + 003_m2_trials (M2) + 004_m4_placement (M4) + 005_m5_pareto (M5) + 006_ask_error (M5) + 007_token_defaults
    assert get_user_version(conn) == 7


def test_experiments_have_token_default_columns(tmp_path):
    conn = connect(tmp_path / "t.db")
    bootstrap(conn)
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(experiments)")}
    assert {"n_prompt", "n_gen"} <= columns


def test_bootstrap_creates_phase1_tables_only(tmp_path):
    conn = connect(tmp_path / "t.db")
    bootstrap(conn)
    tables = _table_names(conn)
    assert EXPECTED_TABLES <= tables
    assert not (tables & PHASE2_TABLES)


def test_bootstrap_is_idempotent(tmp_path):
    conn = connect(tmp_path / "t.db")
    bootstrap(conn)
    assert bootstrap(conn) == 7
    assert get_user_version(conn) == 7


def test_wal_mode(tmp_path):
    conn = connect(tmp_path / "t.db")
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode == "wal"


def test_settings_roundtrip(tmp_path):
    conn = connect(tmp_path / "t.db")
    bootstrap(conn)
    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?)",
        ("default_devices", '["ROCm0"]'),
    )
    conn.commit()
    row = conn.execute("SELECT value FROM settings WHERE key = ?", ("default_devices",)).fetchone()
    assert row["value"] == '["ROCm0"]'


def test_list_trials_ordering(tmp_path):
    """Default id-ascending; newest_first flips the window so a limited call
    returns the newest rows (dashboard Recent trials)."""
    conn = connect(tmp_path / "t.db")
    bootstrap(conn)
    experiment_id = create_experiment(conn, {"name": "order"})
    ids = [insert_trial(conn, {"experiment_id": experiment_id, "config": {}})
           for _ in range(3)]
    assert [t["id"] for t in list_trials(conn)] == ids
    assert [t["id"] for t in list_trials(conn, newest_first=True)] == list(reversed(ids))
    assert [t["id"] for t in list_trials(conn, limit=2)] == ids[:2]
    assert [t["id"] for t in list_trials(conn, limit=2, newest_first=True)] == ids[::-1][:2]


# ------------------------------------------------- schema guard (audit ST-10b)

# Every column PRAGMA reports must appear in the repo's INSERT tuple, except
# columns the schema deliberately supplies:
#   id             INTEGER PRIMARY KEY (autoincrement)
#   *_at           TEXT NOT NULL DEFAULT strftime(...)
#   models.sha256  lazy cache — set only via set_model_sha256(); the upsert
#                  must not clobber a cached hash on re-scan (repo.py docstring)
# A migration that adds a column turns this red until the tuple — or this
# allowlist, with a reason — is updated. settings has no row tuple (key/value
# upsert), so there is nothing to compare.
_ROW_TUPLES = {
    "machines": repo._MachineRow,
    "builds": repo._BuildRow,
    "models": repo._ModelRow,
    "experiments": repo._ExperimentRow,
    "trials": repo._TRIAL_ROW,
    "measurements": repo._MEASUREMENT_ROW,
    "resource_samples": repo._RESOURCE_ROW,
}

_SCHEMA_SUPPLIED = {
    "machines": {"id", "captured_at"},
    "builds": {"id", "detected_at"},
    "models": {"id", "sha256", "added_at"},
    "experiments": {"id", "created_at"},
    "trials": {"id"},
    "measurements": {"id"},
    "resource_samples": {"id"},
}


def test_repo_row_tuples_match_schema(tmp_path):
    conn = connect(tmp_path / "schema.db")
    bootstrap(conn)
    for table, tup in _ROW_TUPLES.items():
        pragma = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        omitted = pragma - set(tup) - _SCHEMA_SUPPLIED[table]
        bogus = set(tup) - pragma
        assert not omitted, (
            f"{table}: schema columns the INSERT tuple omits: {sorted(omitted)}")
        assert not bogus, (
            f"{table}: tuple columns absent from the schema: {sorted(bogus)}")
