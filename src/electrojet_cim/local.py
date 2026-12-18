"""Local (1-D) approximations at a coast or shelf, to test against the 2.5-D FEM.

The usual practice for the sea-floor field under a finite electrojet is to treat
each place as if the layering under it extended sideways for ever. Two versions:

* **local 1-D exact**: the exact layered-earth solution (spectral.py) for the
  column under the point (water, then earth), at the sea floor;
* **local-p CIM**: the complex image method with that column's image depth p
  (PV98), giving the surface field, carried down to the sea floor by the plane
  wave's E(d)/E(0).

Against the coupled FEM (induction_fem.fem25d_coupled), "local exact vs FEM" is
the coast effect (the lateral coupling a 1-D model leaves out) and "local CIM vs
local exact" is the CIM's own kernel error. The model is any object with
``earth`` (an induction_fem LayeredEarth) and either ``water_depth(y)``
(ShelfModel) or ``coast_y``/``ocean_depth`` (CoastModel); a LayeredModel has no water.
"""
from __future__ import annotations

import numpy as np

from .cim import cim_surface_fields
from .depth import plane_wave_transfer
from .fields import DEFAULT_GRID
from .geometry import image_depth_horizontal, surface_impedance
from .spectral import SpectralGrid, solve_sheet, u_current_spectrum

EarthLayers = list[tuple[float, float]]


def water_depth(model, north) -> np.ndarray:
    """Water depth (m) at ``north`` for a ShelfModel, CoastModel or LayeredModel."""
    north = np.asarray(north, dtype=float)
    if hasattr(model, "water_depth"):
        return model.water_depth(north)
    if hasattr(model, "coast_y"):
        return np.where(north < model.coast_y, float(model.ocean_depth), 0.0)
    return np.zeros(north.shape)


def column_layers(model, depth_w: float) -> EarthLayers:
    """The 1-D column under ``depth_w`` metres of the model's sea water: (rho, thickness) top down."""
    rho, thick = list(model.earth.rho), list(model.earth.thickness) + [np.inf]
    if depth_w <= 0:
        return list(zip(rho, thick, strict=True))
    if depth_w >= thick[0]:
        raise ValueError("water deeper than the first earth layer")
    rho_w = float(getattr(model, "ocean_rho", 0.3))
    return [(rho_w, float(depth_w)), (rho[0], thick[0] - depth_w)] + list(zip(rho[1:], thick[1:], strict=True))


def local_seafloor_field(model, T: float, I0: complex, L: float, h: float, north, east, method: str = "exact",
                         grid: SpectralGrid = DEFAULT_GRID) -> np.ndarray:
    """Horizontal E (V/m) at the top of the solid earth, each point treated as
    its own 1-D column: shape (2, n_north, n_east) [north, east].

    ``method`` "exact" uses the exact layered solution of the column at the
    sea floor; "cim" uses the CIM with the column's p, times the plane wave's
    E(d)/E(0) down to the sea floor."""
    north = np.atleast_1d(np.asarray(north, dtype=float))
    east = np.atleast_1d(np.asarray(east, dtype=float))
    d_w = water_depth(model, north)
    out = np.empty((2, north.size, east.size), dtype=complex)
    if method == "exact":
        jx, jy = u_current_spectrum(grid, I0, L)
    elif method != "cim":
        raise ValueError(f"method must be 'exact' or 'cim', not {method!r}")
    for d in np.unique(d_w):
        rows = np.flatnonzero(d_w == d)
        layers = column_layers(model, float(d))
        Xn, Ye = np.meshgrid(north[rows], east, indexing="ij")
        if method == "exact":
            sol = solve_sheet(grid, jx, jy, h, T, layers, depth=float(d))
            out[:, rows] = sol.at_points(Xn, Ye, which="E")
        else:
            p = image_depth_horizontal(surface_impedance(layers, T), T)
            _, e = cim_surface_fields(I0, L, h, p, 2.0 * np.pi / T, Xn, Ye)
            out[:, rows] = e * plane_wave_transfer(layers, T, [float(d)])[0]
    return out


def column_conductance(model, depth_w: float, top: float | None = None) -> float:
    """Conductance (S) of the column's conductive top: the sea water if any, else
    the first earth layer (to ``top`` m if given)."""
    layers = column_layers(model, depth_w)
    rho, t = layers[0]
    return float((t if top is None else min(t, top)) / rho)


def adjustment_distance(conductance: float, resistance: float) -> float:
    """sqrt(S R) (m) of Ranganayaki & Madden (1980): how far current in a surface
    layer of conductance S (S) over a resistive layer of resistance R (ohm m^2)
    must travel before it leaks down."""
    return float(np.sqrt(conductance * resistance))


def coast_effect_width(x, err, x_coast: float, side: str, tol: float = 0.1) -> float:
    """Distance (m) from ``x_coast`` beyond which ``err`` (relative) stays below
    ``tol`` on ``side`` ("sea": x < x_coast; "land": x > x_coast); nan if it never does."""
    if side not in ("sea", "land"):
        raise ValueError("side must be 'sea' or 'land'")
    x, err = np.asarray(x, float), np.asarray(err, float)
    sel = x < x_coast if side == "sea" else x > x_coast
    dist, e = np.abs(x[sel] - x_coast), err[sel]
    order = np.argsort(dist)
    dist, e = dist[order], e[order]
    bad = np.flatnonzero(e >= tol)
    if bad.size == 0:
        return 0.0
    if bad[-1] == dist.size - 1:
        return float("nan")
    return float(0.5 * (dist[bad[-1]] + dist[bad[-1] + 1]))
