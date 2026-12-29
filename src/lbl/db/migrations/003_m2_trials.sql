-- 003_m2_trials.sql — M2: runtime facts the runner persists per trial.
-- Preflight records the VRAM/RAM baselines (SPEC 5.4 step 1) and step 7 persists
-- per-stage exit codes. Log paths stay deterministic under data/artifacts/<trial_id>/
-- (SPEC 4) so they need no column; server_log_path already exists in 001.

ALTER TABLE trials ADD COLUMN vram_baseline_mb REAL;
ALTER TABLE trials ADD COLUMN ram_available_baseline_mb REAL;
ALTER TABLE trials ADD COLUMN exit_codes TEXT NOT NULL DEFAULT '{}';  -- JSON {stage: exit_code}
