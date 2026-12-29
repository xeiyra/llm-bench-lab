-- 006_ask_error.sql — M5: the bayesian ask path records its failure on the
-- experiment so the experiment page can show why it paused; NULL = no error.
ALTER TABLE experiments ADD COLUMN error TEXT;