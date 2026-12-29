-- 002_experiments_devices.sql — M1: experiments persist their selected devices.
-- Required by plan-m1 A5 (build and device selectable at experiment creation);
-- the devices belong to the experiment, not to the M4 parameter space, so a
-- new column beats stashing them in `space`. 001_initial.sql is untouched.

ALTER TABLE experiments ADD COLUMN devices TEXT NOT NULL DEFAULT '[]';  -- JSON list of device names