"""Trial ranking over an experiment's completed trials (shared read model).

One source for both consumers of "which trials rank best": the remeasure-top-K
API (ranked list, top K by objective value) and the experiment page's
optimal-parameters panel (best trial / stored Pareto front). Dissolves the
ui panel's admitted mirror of the API's private ranking (S6): the panel
consumes this function instead of re-implementing it.
"""

from __future__ import annotations

from typing import Any

from .benchmarks import metric_value
from .db.repo import list_measurements, list_trials


def rank_trials(conn, experiment: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank the experiment's completed trials (plan-m5): single-objective by
    the objective value (direction-aware; trials missing the metric are not
    rankable), multi-objective by the stored Pareto front (front members
    first, in id order; the rest follow). No objectives: every completed
    trial with an explicit-null value."""
    trials = [t for t in list_trials(conn, experiment_id=int(experiment["id"]))
              if t["status"] == "completed"]
    objectives = experiment.get("objectives") or []
    if len(objectives) <= 1:
        if not objectives:
            return [{"trial_id": int(t["id"]), "value": None, "pareto": None}
                    for t in trials]
        obj = objectives[0]
        metric = obj.get("metric")
        direction = obj.get("direction", "maximize")
        scored = []
        for t in trials:
            value = metric_value(list_measurements(conn, int(t["id"])), metric)
            if value is None:
                continue  # missing objective metric: explicit null, not ranked
            scored.append({"trial_id": int(t["id"]), "value": value, "pareto": None})
        scored.sort(key=lambda e: e["value"], reverse=(direction == "maximize"))
        return scored
    front = {int(i) for i in (experiment.get("pareto") or [])}
    ordered = sorted(trials, key=lambda t: (int(t["id"]) not in front, int(t["id"])))
    return [{"trial_id": int(t["id"]), "value": None,
             "pareto": int(t["id"]) in front} for t in ordered]