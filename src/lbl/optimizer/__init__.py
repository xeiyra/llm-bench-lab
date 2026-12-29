"""Grid/random strategies and parameter spaces (SPEC §7.1/§7.2).

M5 adds the Bayesian ask-tell manager (:mod:`lbl.optimizer.bayesian`), the
Pareto front (:mod:`lbl.optimizer.pareto`) and staged constraint pruning
(:mod:`lbl.optimizer.pruning`) — submodules, kept out of this package's flat
re-exports so grid/random stay the only upfront-expansion strategies.
"""

from .space import MAX_GRID_CONFIGS, expand_space, values_for
from .strategy import (
    build_configs,
    estimate_experiment_seconds,
    estimate_trial_seconds,
    random_configs,
)

__all__ = [
    "MAX_GRID_CONFIGS",
    "build_configs",
    "estimate_experiment_seconds",
    "estimate_trial_seconds",
    "expand_space",
    "random_configs",
    "values_for",
]