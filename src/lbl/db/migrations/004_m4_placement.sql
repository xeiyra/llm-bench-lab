-- 004_m4_placement.sql — M4 (SPEC §5.3/§7.1, plan-m4): placement estimate on
-- trials + the iGPU escape hatch on experiments. 001-003 untouched.

ALTER TABLE trials ADD COLUMN placement TEXT;  -- JSON {vram_peak_mb, ram_peak_mb, components}; NULL when not computed

ALTER TABLE experiments ADD COLUMN allow_igpu INTEGER NOT NULL DEFAULT 0;