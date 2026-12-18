"""Thin-sheet model: the sea as a thin conducting sheet on a layered earth (docs/07 §7.6).

The sea water is a sheet of conductance S(x, y) = water depth / rho_w at the
surface (Price 1949; Vasseur & Weidelt 1977). It carries the depth-integrated
current K_s = S E, with E the horizontal field at the surface. Below it lies a
layered earth, above it air. In the Fourier domain the field of a surface
current splits into two modes:

* TE (divergence-free part): E^ = -Z_TE(k) K^, with Z_TE = i omega mu0 C/(1 + k C),
  the earth below (C-response, as in :mod:`electrojet_cim.spectral`) and the
  air above in parallel. The same factor gives the source's field.
* TM (curl-free part, carried by charges where S changes): the sheet current
  leaks down into the earth, div K_s = -J_z, and E^ = -Z_TM(k) K^ with Z_TM the
  TM impedance of the layered earth (:func:`tm_impedance`); none flows in the
  air. This galvanic leakage is what the adjustment distance sqrt(S R)
  (Ranganayaki & Madden 1980) describes in its long-wavelength limit.

With a uniform background sheet S_b the integral equation
E = E_b + G_b[(S - S_b) E] is solved in the contracting form of Pankratov et al.
(1995) and Singer (1995): with chi = (S + S_b) E / (2 sqrt(S_b)) and
R = (S - S_b)/(S + S_b),

    chi = sqrt(S_b) E_b + M (R chi),   M = (Y - S_b)/(Y + S_b) per mode, |M| <= 1,

Y the earth's (and, for TE, the air's) admittance: R multiplies in space, M in
the Fourier domain, and |R| < 1, so the operator never expands. GMRES on the
periodic grid, with FFTs for M.

The sheet is in Fourier space on a periodic grid, so the map repeats with the
grid's period: the real coast and sea must lie well inside it.

The total depth-integrated earth current is K_s plus the current in the layered
earth below, whose TE part is D(k) E^ (D the TE depth integral of spectral.py)
and whose TM part cancels K_s's: the total is divergence-free. Its stream
function therefore holds exactly.

The approximation is that the sheet is thin. At 300 s the skin depth in sea
water (0.3 ohm m) is 4.8 km, so a 4 km deep ocean is not thin; docs/07 §7.6
gives the error against the 2.5-D FEM, which models the water's thickness.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft
from scipy.sparse.linalg import LinearOperator, gmres

from .geometry import MU0
from .spectral import (
    EarthLayers,
    SpectralGrid,
    _check_layers,
    _depth_integral,
    _layer_tables,
    _transfer,
    layer_index,
    stream_function_hat,
)

RHO_SEA = 0.3  # ohm m


def tm_impedance(k, earth_layers: EarthLayers, T: float) -> np.ndarray:
    """TM impedance E_h/H_h (ohm) at the top of a layered earth, quasi-static.

    In layer j the TM intrinsic impedance is Gamma_j / sigma_j, with
    Gamma_j = sqrt(k^2 + i omega mu0 sigma_j); the usual recursion combines the
    layers. A uniform earth gives Gamma/sigma; at k = 0 it equals the TE
    impedance i omega mu0 C(0) (the plane wave has no mode); for k >> 1/delta
    it is k/sigma_top, the spreading resistance of a static current."""
    _check_layers(earth_layers)
    k = np.asarray(k, dtype=float)
    omega = 2.0 * np.pi / T
    sigma = [1.0 / rho for rho, _ in earth_layers]
    gamma = [np.sqrt(k * k + 1j * omega * MU0 * s) for s in sigma]
    Z = gamma[-1] / sigma[-1]
    for j in range(len(earth_layers) - 2, -1, -1):
        zeta = gamma[j] / sigma[j]
        e = np.exp(-2.0 * gamma[j] * earth_layers[j][1])
        th = (1.0 - e) / (1.0 + e)
        Z = zeta * (Z + zeta * th) / (zeta + Z * th)
    return Z


@dataclass
class ThinSheetSolution:
    """Surface field of a source over a thin sheet S on a layered earth.

    Arrays are on the sorted grid (as :class:`SpectralFields`): index [iy, ix]
    with x north (axis 1) and y east (axis 0); vectors are [north, east]."""

    grid: SpectralGrid
    T: float
    S: np.ndarray  # (n, n) sheet conductance (S), sorted grid
    E: np.ndarray  # (2, n, n) horizontal E at the surface (V/m)
    K_sheet: np.ndarray  # (2, n, n) current in the sheet (A/m)
    K_total: np.ndarray  # (2, n, n) all the earth current, depth-integrated (A/m)
    psi: np.ndarray  # (n, n) stream function of K_total (A)
    iterations: int
    residual: float
    S_b: float
    earth_layers: EarthLayers
    E_te_hat: np.ndarray  # (2, n, n) divergence-free part of the surface E, FFT order (V m)

    @property
    def coords(self) -> np.ndarray:
        return self.grid.sorted_coords()

    def stream_function_below(self, depth: float) -> np.ndarray:
        """Stream function (A, sorted grid) of the earth current below ``depth`` (m, > 0).

        Below the sheet the TE part of the current is horizontal and
        divergence-free; the TM part (the sheet's leakage) is horizontal only
        along k and has no curl. So psi of the TE part is the curl part of all
        the current below the plane (its Helmholtz projection): exact for the
        curl, while the leakage crossing the plane has no stream function.
        Below the depth, sum_j sigma_j int t dz = t(k, depth) times the depth
        integral of the stack that starts at ``depth``."""
        if not depth > 0:
            raise ValueError("depth must be positive (use psi for all the current)")
        layers, top = [], 0.0
        for rho, thick in self.earth_layers:
            bottom = top + thick
            if bottom > depth:
                layers.append((rho, bottom - max(top, depth)))
            top = bottom
        k = np.hypot(*self.grid.wavenumbers())
        omega = 2.0 * np.pi / self.T
        tab = _layer_tables(k, self.earth_layers, omega)
        t, _ = _transfer(tab, layer_index(self.earth_layers, depth), depth)
        below = t * _depth_integral(_layer_tables(k, layers, omega)) * self.E_te_hat
        psi = _ifft(stream_function_hat(self.grid, below[0], below[1]), self.grid.dx)
        return np.fft.fftshift(psi, axes=(-2, -1))


def _fft(a: np.ndarray, dx: float) -> np.ndarray:
    return sfft.fft2(a, axes=(-2, -1), workers=-1) * dx * dx


def _ifft(a: np.ndarray, dx: float) -> np.ndarray:
    return sfft.ifft2(a, axes=(-2, -1), workers=-1) / (dx * dx)


def solve_thin_sheet(grid: SpectralGrid, jx_hat: np.ndarray, jy_hat: np.ndarray, h: float, T: float,
                     earth_layers: EarthLayers, S: np.ndarray, S_b: float | None = None, tol: float = 1e-9,
                     restart: int = 60, maxiter: int = 40) -> ThinSheetSolution:
    """Solve for the surface field of a divergence-free source sheet (jx_hat,
    jy_hat at height h, as for :func:`spectral.solve_sheet`) over the thin sheet
    ``S`` (sorted grid, siemens) on ``earth_layers``.

    ``S_b`` is the background conductance of the contracting iteration (any
    positive value gives the same answer; default the geometric mean of the
    sheet's largest value and 1 S). ``tol`` is GMRES's relative residual."""
    if not h > 0:
        raise ValueError("source height h must be positive")
    S = np.asarray(S, dtype=float)
    if S.shape != (grid.n, grid.n) or np.any(S < 0) or not np.all(np.isfinite(S)):
        raise ValueError("S must be a finite, non-negative (n, n) array")
    smax = float(S.max())
    S_b = float(np.sqrt(max(smax, 1.0))) if S_b is None else float(S_b)
    if not S_b > 0:
        raise ValueError("S_b must be positive")
    omega = 2.0 * np.pi / T
    dx = grid.dx
    kx, ky = grid.wavenumbers()
    k = np.hypot(kx, ky)
    tab = _layer_tables(k, earth_layers, omega)
    c = tab.c_surface
    iwm = 1j * omega * MU0
    Y_te = (1.0 + k * c) / (iwm * c)  # earth below and air above
    Y_tm = 1.0 / tm_impedance(k, earth_layers, T)
    Y_tm[0, 0] = Y_te[0, 0]  # k = 0: no mode
    M_te = (Y_te - S_b) / (Y_te + S_b)
    M_tm = (Y_tm - S_b) / (Y_tm + S_b)
    with np.errstate(divide="ignore", invalid="ignore"):
        ux, uy = kx / k, ky / k
    ux[0, 0] = uy[0, 0] = 0.0

    def split(V):
        """(TE, TM) parts of a spectral vector field; at k = 0 all of it is 'TE'."""
        par = ux * V[0] + uy * V[1]
        tm = np.stack([ux * par, uy * par])
        return V - tm, tm

    # background: the layered earth under a uniform sheet S_b
    c_b = c / (1.0 + iwm * c * S_b)
    E_b_hat = -iwm * np.exp(-k * h) * c_b / (1.0 + k * c_b) * np.stack([jx_hat, jy_hat])
    E_b = _ifft(E_b_hat, dx)

    S_f = np.fft.ifftshift(S)  # FFT order, like the grid's coordinates
    R = (S_f - S_b) / (S_f + S_b)
    a = np.sqrt(S_b)
    shape = (2, grid.n, grid.n)

    def apply(v: np.ndarray) -> np.ndarray:
        chi = v.reshape(shape)
        te, tm = split(sfft.fft2(R[None] * chi, axes=(-2, -1), workers=-1))
        out = chi - sfft.ifft2(M_te * te + M_tm * tm, axes=(-2, -1), workers=-1)
        return out.ravel()

    A = LinearOperator((2 * grid.n * grid.n,) * 2, matvec=apply, dtype=complex)
    rhs = (a * E_b).ravel()
    count = [0]

    def cb(_):
        count[0] += 1

    chi, info = gmres(A, rhs, rtol=tol, atol=0.0, restart=restart, maxiter=maxiter, callback=cb,
                      callback_type="pr_norm")
    if info != 0:
        raise RuntimeError(f"thin-sheet GMRES did not converge (info {info}, {count[0]} iterations)")
    chi = chi.reshape(shape)
    residual = float(np.linalg.norm(apply(chi.ravel()) - rhs) / np.linalg.norm(rhs))
    E = 2.0 * a * chi / (S_f + S_b)[None]
    K_s = S_f[None] * E
    E_hat, Ks_hat = _fft(E, dx), _fft(K_s, dx)
    total_hat = Ks_hat + _depth_integral(tab)[None] * E_hat
    te, _ = split(total_hat)  # div K = 0: its TM part is zero (k > 0)
    E_te_hat, _ = split(E_hat)
    K_tot = _ifft(te, dx)
    psi = _ifft(stream_function_hat(grid, te[0], te[1]), dx)

    def srt(a):
        return np.fft.fftshift(a, axes=(-2, -1))

    return ThinSheetSolution(grid, float(T), S, srt(E), srt(K_s), srt(K_tot), srt(psi), count[0], residual, S_b,
                             list(earth_layers), E_te_hat)
