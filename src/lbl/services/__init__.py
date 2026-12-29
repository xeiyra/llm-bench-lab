"""Service layer: machine/build/model inventory and experiment persistence.

UI routes render from these services; the JSON API exposes the same logic
(SPEC §2.3). No runner lifecycle, queue or telemetry here — those are M2+.
"""