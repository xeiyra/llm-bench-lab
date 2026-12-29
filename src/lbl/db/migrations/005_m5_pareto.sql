-- 005_m5_pareto.sql — M5 (SPEC §7.4, plan-m5): the Pareto front of a
-- multi-objective experiment. 001-004 untouched.

ALTER TABLE experiments ADD COLUMN pareto TEXT;  -- JSON list of trial ids; NULL = not computed
