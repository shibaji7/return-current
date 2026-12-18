"""How deep does the induced current go? Depth scales and depth metrics.

Two exact statements underpin the depth figures (docs/06):

* **A finite source decays faster than it turns.** In a uniform earth a
  horizontal wavenumber k decays as exp(-Gamma z) with
  Gamma = sqrt(k^2 + 2i/delta^2) = a + i b. Then a b = 1/delta^2 exactly
  (Im Gamma^2 = 2/delta^2) and a >= 1/delta >= b, with equality only at k = 0.
  The phase first reverses at z = pi/b, where the amplitude has fallen to
  exp(-pi a/b) = exp(-pi (a delta)^2) <= exp(-pi) = 4.3 %. The plane wave
  (k = 0) is the worst case. See :func:`decay_and_phase_rates`.
* **No net earth current crosses a vertical plane across the electrojet, at
  any depth.** The Fukushima-equivalent source has J^_y ~ k_x^2 / k^2, zero on
  k_x = 0 for every k_y != 0, and a layered earth answers each k separately.
  So int J_east dx = 0 at every depth and period (in the periodic spectral
  code: the k = 0 cell's contribution, of order L/period). See
  :func:`net_current_across_midplane`.

Depth scale: delta = sqrt(2 rho / (omega mu0)) for a uniform earth; for a
layered one delta* = 2 Re p with p = Z/(i omega mu0), which equals delta for a
uniform earth and is twice the centroid depth of the in-phase current (§1.6).
"""
from __future__ import annotations

import numpy as np

from .geometry import MU0, image_depth_horizontal, surface_impedance
from .spectral import (
    EarthLayers,
    SpectralFields,
    _layer_tables,
    _transfer,
    layer_index,
    sheet_fields_at_depths,
    stream_function_hat,
)


def skin_depth(rho: float, T: float) -> float:
    """Plane-wave skin depth (m) of a uniform earth of resistivity rho (ohm m)."""
    return float(np.sqrt(2.0 * rho / (2.0 * np.pi / T * MU0)))


def effective_skin_depth(earth_layers: EarthLayers, T: float) -> float:
    """delta* = 2 Re p (m): delta for a uniform earth, twice the in-phase current's centroid depth in general."""
    return float(2.0 * image_depth_horizontal(surface_impedance(earth_layers, T), T).real)


def decay_and_phase_rates(k, rho: float, T: float) -> tuple[np.ndarray, np.ndarray]:
    """(a, b) = (Re, Im) of Gamma = sqrt(k^2 + i omega mu0 / rho) (1/m): the
    rates at which wavenumber k decays and turns in phase with depth."""
    k = np.asarray(k, dtype=float)
    gamma = np.sqrt(k * k + 1j * (2.0 * np.pi / T) * MU0 / rho)
    return gamma.real, gamma.imag


def plane_wave_transfer(earth_layers: EarthLayers, T: float, z) -> np.ndarray:
    """E(z)/E(0) of the plane wave (k = 0) in a layered earth, at depths z >= 0."""
    z = np.atleast_1d(np.asarray(z, dtype=float))
    tab = _layer_tables(np.zeros(1), earth_layers, 2.0 * np.pi / T)
    return np.array([_transfer(tab, layer_index(earth_layers, zi), zi)[0][0] for zi in z])


def semi_major(J: np.ndarray) -> np.ndarray:
    """Largest magnitude over a cycle of a vector phasor J (components on axis 0):
    the semi-major axis of its polarization ellipse. Re(J e^{i w t}) = a cos - b sin."""
    a, b = np.real(J), np.imag(J)
    aa, bb, ab = (a * a).sum(axis=0), (b * b).sum(axis=0), (a * b).sum(axis=0)
    return np.sqrt(0.5 * (aa + bb) + np.sqrt(0.25 * (aa - bb) ** 2 + ab * ab))


def depth_quantiles(z: np.ndarray, a: np.ndarray, q=(0.5, 0.9)) -> np.ndarray:
    """Depths above which the fractions ``q`` of int a dz lie (trapezoidal; a >= 0)."""
    z, a = np.asarray(z, float), np.asarray(a, float)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(z))])
    return np.interp(np.asarray(q, float) * cum[-1], cum, z)


def first_reversal(z: np.ndarray, J: np.ndarray, ref: str = "surface") -> tuple[float, float] | None:
    """Depth below the reference at which the phasor J(z) (one component) has
    turned by pi from its phase there, and |J| at that depth over |J| at the
    reference; None if it never turns that far.

    ref "surface" uses z[0]. ref "peak" uses the depth of largest |J|: in a
    layered earth the surface current can be small (a resistive top layer)
    and the main current deeper, so "reversed relative to the main current" is
    the meaningful question. In a uniform earth the two agree."""
    z, J = np.asarray(z, float), np.asarray(J, complex)
    if ref not in ("surface", "peak"):
        raise ValueError(f"ref must be 'surface' or 'peak', not {ref!r}")
    i0 = 0 if ref == "surface" else int(np.argmax(np.abs(J)))
    z, J = z[i0:], J[i0:]
    phase = np.unwrap(np.angle(J)) - np.angle(J[0])
    turned = np.abs(phase) >= np.pi
    if not turned.any():
        return None
    i = int(np.argmax(turned))
    f = (np.pi - abs(phase[i - 1])) / (abs(phase[i]) - abs(phase[i - 1]))
    zr = z[i - 1] + f * (z[i] - z[i - 1])
    mag = np.exp(np.interp(zr, z[i - 1:i + 1], np.log(np.abs(J[i - 1:i + 1]))))
    return float(zr), float(mag / abs(J[0]))


def net_current_across_midplane(sol: SpectralFields, east: float = 0.0) -> tuple[complex, float]:
    """(int J_east dx, int |J_east| dx) along the line y = ``east`` at the solution's
    depth, over the whole periodic grid (A/m). The first is zero but for the
    k = 0 cell (see :func:`k0_midplane_current`)."""
    _, Y, _, E = sol.on_grid()
    row = int(np.argmin(np.abs(Y[:, 0] - east)))
    Je = sol.sigma * E[1][row]
    return complex(Je.sum() * sol.grid.dx), float(np.abs(Je).sum() * sol.grid.dx)


def k0_midplane_current(sol: SpectralFields) -> complex:
    """The k = 0 cell's share of int J_east dx: sigma E^_y(0) / period."""
    return complex(sol.sigma * sol.e_hat[1][0, 0] / sol.grid.period)


def current_profiles(grid, jx_hat: np.ndarray, jy_hat: np.ndarray, h: float, T: float, earth_layers: EarthLayers,
                     depths, x, y) -> np.ndarray:
    """Earth current J = sigma E (A/m^2) at points (x, y) for every depth: shape
    (n_depth, 2, n_points) [north, east]. Exact (the same sums as
    :class:`SpectralFields`); cheap for a few points and many depths."""
    omega = 2.0 * np.pi / T
    kx, ky = grid.wavenumbers()
    k = np.hypot(kx, ky)
    tab = _layer_tables(k, earth_layers, omega)
    c = tab.c_surface
    e_surf = -1j * omega * MU0 * np.exp(-k * h) * (c / (1.0 + k * c)) * np.stack([jx_hat, jy_hat])
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    phase = np.exp(1j * (kx[None] * x[:, None, None] + ky[None] * y[:, None, None]))
    w = e_surf[:, None] * phase[None] / grid.period**2
    out = np.empty((len(depths), 2, x.size), dtype=complex)
    for i, z in enumerate(depths):
        j = layer_index(earth_layers, float(z))
        t, _ = _transfer(tab, j, float(z))
        out[i] = (w * t).sum(axis=(-2, -1)) / earth_layers[j][0]
    return out


def current_below(grid, jx_hat: np.ndarray, jy_hat: np.ndarray, h: float, T: float, rho: float, depths) -> np.ndarray:
    """Stream functions (A) of all the earth current below each depth, in a
    uniform earth: K_below(z) = int_z^inf J dz' = sigma E^(k, z) / Gamma(k),
    exactly, since E^ ~ exp(-Gamma z) for each wavenumber.

    Shape (n_depth, n, n) on the sorted grid, complex (Re psi belongs to Re J).
    At z = 0 this is the depth-integrated current K. Contours at equal steps
    carry equal current between them, so they can be counted in kA, and the
    current crossing a line between two points is the difference of psi there."""
    layers = [(float(rho), float("inf"))]
    k = np.hypot(*grid.wavenumbers())
    gamma = _layer_tables(k, layers, 2.0 * np.pi / T).gamma[0]
    out = []
    for sol in sheet_fields_at_depths(grid, jx_hat, jy_hat, h, T, layers, depths):
        below = sol.sigma * sol.e_hat / gamma
        out.append(sol._invert(stream_function_hat(grid, *below)))
    return np.array(out)
