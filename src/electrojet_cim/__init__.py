"""Finite electrojet with field-aligned currents over a layered earth (Pirjola & Viljanen 1998).

Physics modules: :mod:`.cim` (complex image method), :mod:`.spectral` (exact
2-D Fourier reference), :mod:`.fukushima` (free-space theorem check),
:mod:`.geometry` (plane-wave impedance and image depth) and :mod:`.fields`
(public API). Figures live in :mod:`.plotting`, imported on demand so the
physics can be used without matplotlib.
"""
from __future__ import annotations

from .fields import (
    field_from_exact_U_current,
    field_from_U_current,
    image_return_current_across_midplane,
    return_current_across_midplane,
    u_current_solution,
)
from .geometry import image_depth_horizontal, image_depth_vertical, surface_impedance
from .spectral import SpectralGrid, c_response

_PLOTTING = (
    "plot_2d_ionospheric_and_ground_current",
    "plot_2d_ionospheric_current_and_electric_field",
    "plot_circular_ionospheric_and_ground_current",
    "plot_ground_current_pattern",
    "plot_ionospheric_current_pattern",
    "plot_return_current_profile",
    "plot_uniform_earth_helix_3d",
    "plot_validation_profiles",
)


def __getattr__(name: str):
    if name in _PLOTTING:
        from . import plotting

        return getattr(plotting, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SpectralGrid",
    "c_response",
    "field_from_exact_U_current",
    "field_from_U_current",
    "image_depth_horizontal",
    "image_depth_vertical",
    "image_return_current_across_midplane",
    "return_current_across_midplane",
    "surface_impedance",
    "u_current_solution",
    *_PLOTTING,
]
