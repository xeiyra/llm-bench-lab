-- 007_token_defaults.sql — the builder's read/generate token fields stored on
-- the experiment (bench -p/-n defaults). NULL = unset: trials keep the
-- runner's built-in defaults (n_prompt 512, n_gen 128), so experiments
-- created before this migration behave unchanged.
ALTER TABLE experiments ADD COLUMN n_prompt INTEGER;
ALTER TABLE experiments ADD COLUMN n_gen INTEGER;