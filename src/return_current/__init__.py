"""Two-layer plane-wave return-current toolkit."""
from .cases import CASE_A, CASE_B, CASE_C, CASES, EarthCase, all_cases, get_case
from .currents import (
    CurrentCaptureRow,
    ampere_cumulative_current,
    cumulative_integral,
    current_density,
    electric_field,
    layer_current_breakdown,
    layered_depth_grid,
    total_current_finite,
    total_current_infinite,
    total_current_summary,
)
from .earth_model import TwoLayerFields, layer_params, two_layer_fields
from .plotting import build_all_figures, plot_abs_phase, plot_cumulative_re_im, plot_helical_3d

__version__ = "0.2.0"

__all__ = [
    "CASES",
    "CASE_A",
    "CASE_B",
    "CASE_C",
    "CurrentCaptureRow",
    "EarthCase",
    "TwoLayerFields",
    "all_cases",
    "ampere_cumulative_current",
    "build_all_figures",
    "cumulative_integral",
    "current_density",
    "electric_field",
    "get_case",
    "layer_current_breakdown",
    "layer_params",
    "layered_depth_grid",
    "plot_abs_phase",
    "plot_cumulative_re_im",
    "plot_helical_3d",
    "total_current_finite",
    "total_current_infinite",
    "total_current_summary",
    "two_layer_fields",
]
