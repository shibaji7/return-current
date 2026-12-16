"""Public field functions for the finite electrojet with field-aligned currents (PV98 U-current).

Coordinates (PV98 Fig. 1): x north, y east, z down; earth surface z = 0. The
electrojet carries I0 along +y from y = -L/2 to y = +L/2 at height h, with a
field-aligned current down into its west end and up out of its east end.

Two independent routes:

* :func:`field_from_U_current`: complex image method on the Fukushima-
  equivalent horizontal system (closed forms; surface fields only).
* :func:`field_from_exact_U_current`: exact quasi-static layered-earth
  solution of the same equivalent system by a 2-D Fourier transform with the
  wavenumber-dependent C-response (any depth z >= 0).

Fukushima's replacement of the vertical currents is itself checked in free
space against the true U geometry (:mod:`electrojet_cim.fukushima`).
"""
from __future__ import annotations

import numpy as np

from .cim import cim_surface_fields
from .geometry import image_depth_horizontal, surface_impedance
from .spectral import SpectralFields, SpectralGrid, solve_sheet, u_current_spectrum

DEFAULT_GRID = SpectralGrid(n=1024, dx=20_000.0)


def _broadcast(x, y, z):
    x, y, z = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (x, y, z)))
    return x, y, z


def field_from_U_current(
    I0: complex,
    L: float,
    h: float,
    T: float,
    earth_layers: list[tuple[float, float]],
    x,
    y,
    z=0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Surface B (3, ...) [T] and horizontal E (2, ...) [V/m] by CIM (PV98).

    The image of the Fukushima-equivalent system sits at z = h + 2p with
    p = Z/(i omega mu0) from the plane-wave surface impedance. The CIM gives
    fields at the surface only, so every ``z`` must be 0.
    """
    x, y, z = _broadcast(x, y, z)
    if np.any(z != 0.0):
        raise ValueError("the CIM gives surface fields only (z = 0); use field_from_exact_U_current at depth")
    p = image_depth_horizontal(surface_impedance(earth_layers, T), T)
    return cim_surface_fields(I0, L, h, p, 2.0 * np.pi / T, x, y)


def u_current_solution(
    I0: complex,
    L: float,
    h: float,
    T: float,
    earth_layers: list[tuple[float, float]],
    depth: float = 0.0,
    grid: SpectralGrid = DEFAULT_GRID,
) -> SpectralFields:
    """Exact solution on the whole spectral grid at one depth (maps, integrated current)."""
    jx, jy = u_current_spectrum(grid, I0, L)
    return solve_sheet(grid, jx, jy, h, T, earth_layers, depth=depth)


def field_from_exact_U_current(
    I0: complex,
    L: float,
    h: float,
    T: float,
    earth_layers: list[tuple[float, float]],
    x,
    y,
    z=0.0,
    grid: SpectralGrid = DEFAULT_GRID,
) -> tuple[np.ndarray, np.ndarray]:
    """B (3, ...) [T] and horizontal E (2, ...) [V/m] at depths z >= 0, exact for a layered earth.

    Same equivalent source as the CIM, but with the full wavenumber-dependent
    earth response instead of the image approximation. Inside the earth the
    induced current density is sigma(z) * E (horizontal; no vertical part).
    """
    x, y, z = _broadcast(x, y, z)
    jx, jy = u_current_spectrum(grid, I0, L)
    b_out = np.empty((3,) + x.shape, dtype=complex)
    e_out = np.empty((2,) + x.shape, dtype=complex)
    for depth in np.unique(z):
        mask = z == depth
        sol = solve_sheet(grid, jx, jy, h, T, earth_layers, depth=float(depth))
        b, e = sol.at_points(x[mask], y[mask])
        b_out[:, mask] = b
        e_out[:, mask] = e
    return b_out, e_out


def return_current_across_midplane(sol: SpectralFields, half_widths) -> np.ndarray:
    """Earth current (A) crossing the plane y = 0 within |x| < X, integrated over all depth.

    ``sol`` must come from :func:`u_current_solution`. Positive values flow
    along +y (with the electrojet), so a return current is negative.
    """
    X, Y, K = sol.integrated_current_on_grid()
    row = np.argmin(np.abs(Y[:, 0]))
    x = X[row]
    ky = K[1, row]
    dx = sol.grid.dx
    return np.array([np.sum(ky[np.abs(x) < w]) * dx + 0.5 * dx * np.sum(ky[np.isclose(np.abs(x), w)]) for w in np.atleast_1d(half_widths)])


def image_return_current_across_midplane(I0: complex, L: float, half_widths) -> np.ndarray:
    """The same quantity for the CIM image sheet: -I0 + (2 I0/pi) arctan(2X/L).

    The image line carries -I0 beneath the electrojet; the image radial
    currents (diverging from the west end, converging into the east end) carry
    current back across y = 0 at |x| > 0, so the net through the whole plane is zero.
    """
    w = np.atleast_1d(np.asarray(half_widths, dtype=float))
    return -I0 + (2.0 * I0 / np.pi) * np.arctan(2.0 * w / L)
