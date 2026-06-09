"""DCLDE 2015 scoring and detector evaluation curves."""

from narw_benchmark.scoring.dclde2015 import dclde2015_score
from narw_benchmark.scoring.curves import (
    compute_fixed_window_curves,
    compute_variable_length_curves,
)

__all__ = ["dclde2015_score", "compute_fixed_window_curves", "compute_variable_length_curves"]
