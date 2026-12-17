"""2.5-D finite elements: a finite electrojet (3-D source) over a layered earth.

The source is the U-current of Pirjola & Viljanen (1998): ``I0`` flowing east
from (0, -L/2) to (0, +L/2) at height ``h``, closed by field-aligned currents.
Axes are PV98's (as in ``electrojet_cim`` and docs Section 3): x north, y east,
z down. The FEM plane is (x, z), so x here is fem2d's across axis ``y``.

By Fukushima's theorem only the divergence-free horizontal *equivalent* current
system induces anything. Over a layered earth it excites only the TE mode,
``E = curl(F z_hat)`` (so E_north = dF/dy, E_east = -dF/dx), with

    lap F - i w mu0 sigma(z) F = i w mu0 psi(x, y) delta(z + h).

``psi`` is the stream function of the equivalent current (J = (d_y psi, -d_x psi)):
``psi = -(I0 / 2 pi) sgn(x) alpha(x, y)``, where alpha is the angle the
electrojet subtends at (x, y). A Fourier transform along the electrojet (east)
leaves, for every wavenumber k_y, the 2-D problem

    (d_x^2 + d_z^2 - k_y^2 - i w mu0 sigma) F^ = i w mu0 psi^(x; k_y) delta(z + h),
    psi^(x; k_y) = -I0 sgn(x) sin(k_y L / 2) / k_y * exp(-|k_y| |x|).

That is fem2d's Q1 problem with an extra k_y^2 mass term and a source spread
along the line z = -h. At k_y = 0 only E_east survives, and it is exactly the
E-polarization field of an infinite line current ``I0 L``
(``fem2d.solve_line_current``). The map is then the Fourier series over k_y
with period ``period`` along the electrojet, i.e. a row of electrojets
``period`` apart (20 480 km by default, as the spectral grid of
``electrojet_cim``).

Only for a laterally uniform earth: with sigma(x, z) the cross-strike current
meets the lateral contrast, charges build up and the TE and TM modes couple.
A coast parallel to the electrojet needs the coupled (E_y, H_y) 2.5-D form.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse.linalg as spla

from .fem2d import LayeredModel, MeshSpec, _few_blas_threads, assemble, build_mesh, solve_line_current
from .reference import MU0, LayeredEarth, LineSource

DEFAULT_PERIOD = 1024 * 20e3  # m, the period of electrojet_cim's FIGURE_GRID


def u_current_stream_function_hat(x: np.ndarray, ky: float, I0: complex, L: float) -> np.ndarray:
    """psi^(x; k_y) = int psi(x, y) exp(-i k_y y) dy for the equivalent current system."""
    x = np.asarray(x, dtype=float)
    amp = I0 * L / 2.0 if ky == 0.0 else I0 * np.sin(ky * L / 2.0) / ky
    return -amp * np.sign(x) * np.exp(-abs(ky) * np.abs(x))


def psi_moments(x: np.ndarray, ky: float, I0: complex, L: float) -> np.ndarray:
    """int psi^(x; k_y) phi_i(x) dx for the piecewise-linear hat functions on ``x``
    (two-point Gauss per element). psi^ jumps at x = 0, which must be a node, so
    it is smooth on every element."""
    g = np.zeros(x.size, dtype=complex)
    dx = np.diff(x)
    for gp in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
        s = 0.5 * (1.0 + gp)
        f = u_current_stream_function_hat(x[:-1] + s * dx, ky, I0, L) * 0.5 * dx
        g[:-1] += f * (1.0 - s)
        g[1:] += f * s
    return g


def _source_load(x: np.ndarray, nz: int, iz_s: int, ky: float, I0: complex, L: float, omega: float) -> np.ndarray:
    """b_i = -i w mu0 int psi^(x) phi_i(x, -h) dx on the source row ``iz_s``."""
    full = np.zeros((x.size, nz), dtype=complex)
    full[:, iz_s] = -1j * omega * MU0 * psi_moments(x, ky, I0, L)
    return full.ravel()


@dataclass
class FEM25DMap:
    """Horizontal E and J = sigma E at one depth on a map grid.

    Arrays are indexed ``[i_north, i_east]``; component 0 is north, 1 is east."""

    north: np.ndarray
    east: np.ndarray
    depth: float
    sigma: float
    E: np.ndarray  # (2, n_north, n_east)
    n_wavenumbers: int = 0
    n_unknowns: int = 0
    info: dict = field(default_factory=dict)

    @property
    def J(self) -> np.ndarray:
        return self.sigma * self.E


def u_current_map(
    earth: LayeredEarth,
    T: float,
    I0: complex,
    L: float,
    h: float,
    depth: float,
    north: np.ndarray,
    east: np.ndarray,
    spec: MeshSpec | None = None,
    k_max: float | None = None,
    period: float = DEFAULT_PERIOD,
) -> FEM25DMap:
    """E and J at ``depth`` (m, inside the earth) under the U-current, from one
    2-D FEM solve per along-track wavenumber k_y = 2 pi m / period, 0 <= k_y <= k_max
    (default 7 / h: the source spectrum is then down by about e^-7)."""
    if depth <= 0.0:
        raise ValueError("depth must be inside the earth (z > 0)")
    spec = spec or MeshSpec(R=1e8)
    k_max = 7.0 / h if k_max is None else k_max
    omega = 2.0 * np.pi / T
    model = LayeredModel(earth)
    x, z = build_mesh(model, T, LineSource(h=h, I=abs(I0)), spec)
    if not (z[0] < -h and depth < z[-1]):
        raise ValueError("mesh does not contain the source and the map depth")
    xc, zc = 0.5 * (x[1:] + x[:-1]), 0.5 * (z[1:] + z[:-1])
    _, Zc = np.meshgrid(xc, zc, indexing="ij")
    sigma = np.where(Zc > 0, earth.sigma_at(Zc), 0.0)
    nx, nz = x.size, z.size
    iz_s = int(np.flatnonzero(np.isclose(z, -h, rtol=0, atol=1e-6))[0])
    interior = np.zeros((nx, nz), dtype=bool)
    interior[1:-1, 1:-1] = True
    idx = np.flatnonzero(interior.ravel())
    j1 = int(np.searchsorted(z, depth))
    j0 = j1 - 1
    t = (depth - z[j0]) / (z[j1] - z[j0])

    def row(F: np.ndarray) -> np.ndarray:  # nodal field at the map depth (Q1: linear in z)
        return (1.0 - t) * F[:, j0] + t * F[:, j1]

    def to_map(v: np.ndarray) -> np.ndarray:  # (..., nx) -> (..., n_north): Q1 is linear in x too
        v = np.atleast_2d(v)
        return np.array([np.interp(north, x, r.real) + 1j * np.interp(north, x, r.imag) for r in v])

    t0 = time.perf_counter()
    line = solve_line_current(model, T, LineSource(h=h, I=I0 * L), mesh=(x, z))
    E_east0 = to_map(row(line.E))[0]  # k_y = 0
    ks = 2.0 * np.pi / period * np.arange(1, int(np.ceil(k_max * period / (2.0 * np.pi))) + 1)
    En, Ee = np.empty((ks.size, nx), dtype=complex), np.empty((ks.size, nx), dtype=complex)
    for m, ky in enumerate(ks):
        A = assemble(x, z, sigma, omega, k2=ky * ky)[idx][:, idx].tocsc()
        F = np.zeros(nx * nz, dtype=complex)
        with _few_blas_threads():
            F[idx] = spla.spsolve(A, _source_load(x, nz, iz_s, ky, I0, L, omega)[idx], permc_spec="MMD_AT_PLUS_A")
        Fm = row(F.reshape(nx, nz))
        En[m] = 1j * ky * Fm
        Ee[m] = -np.gradient(Fm, x, edge_order=2)
    # Fourier series over +-k_y: E_east^ is even in k_y and E_north^ = i k_y F^ is odd
    C, S = np.cos(np.outer(east, ks)), np.sin(np.outer(east, ks))  # (n_east, M)
    E_east = (E_east0[None, :] + 2.0 * C @ to_map(Ee)) / period  # (n_east, n_north)
    E_north = 2j * (S @ to_map(En)) / period
    E = np.stack([E_north.T, E_east.T])  # (2, n_north, n_east)
    return FEM25DMap(
        np.asarray(north, dtype=float), np.asarray(east, dtype=float), float(depth), float(earth.sigma_at(depth)),
        E, n_wavenumbers=ks.size + 1, n_unknowns=idx.size, info={"seconds": time.perf_counter() - t0, "k_max": ks[-1]},
    )
