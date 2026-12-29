"""Starter presets ship as data (plan-m4 decision): JSON files under the
package's ``presets/`` dir (shipped with the wheel), loaded by the API — never
hardcoded in logic. Two presets (SPEC §7.1): a plain baseline as a single
fixed config, and the placement sweep over ``n_cpu_moe`` × ``moe_cache_mib``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# services/presets.py -> services -> lbl; presets ship inside the package, so
# source checkouts and installed wheels resolve the same dir.
PRESETS_DIR = Path(__file__).resolve().parents[1] / "presets"


def list_presets() -> list[dict[str, Any]]:
    """All preset files, sorted by name; unreadable/invalid files are skipped."""
    out: list[dict[str, Any]] = []
    for path in sorted(PRESETS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        data.setdefault("name", path.stem)
        data["source"] = path.name
        out.append(data)
    return out


def get_preset(name: str) -> dict[str, Any] | None:
    for preset in list_presets():
        if preset.get("name") == name:
            return preset
    return None