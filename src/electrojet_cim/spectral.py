"""Exact layered-earth fields of a horizontal ionospheric current sheet (2-D Fourier method).

This is the independent reference for the complex image method. It shares no
code with :mod:`electrojet_cim.cim`.

Method
------
A divergence-free horizontal sheet current J_s(x, y) at height h (z = -h, z
down) excites only the TE mode of a horizontally layered earth. With the 2-D
Fourier transform f^(k) = integral f(r) exp(-i k.r) d^2r, k = |k|, the quasi-
static solution is, at the surface:

    E^(k, 0)  = -i omega mu0 J^_s(k) exp(-k h) G1(k),     G1 = C / (1 + k C)
    B^_h(k,0) = mu0 exp(-k h) G0(k) (J^_y, -J^_x),         G0 = 1 / (1 + k C)
    B^_z(k,z) = -(k_x E^_y - k_y E^_x) / omega             (Faraday)

C(k) is Schmucker's inductive scale length (C-response) of the layered earth,
computed with Gamma_j = sqrt(k^2 + i omega mu0 sigma_j) by the standard
recursion; C(0) = Z/(i omega mu0) = p, the CIM image depth (PV98 eq. 1).
Inside the earth E^(k, z) = E^(k, 0) t(k, z), with t the 1-D TE transfer
function, and B_h follows from Faraday's law: B_x = -i dE_y/dz / omega,
B_y = i dE_x/dz / omega. The TE mode has no vertical E or J in the earth.

Kernels
-------
``"layered"``: exact C(k) (the reference).
``"cim"``: C(k) = tanh(k p)/k, i.e. G0 = (1 + e^{-2kp})/2, G1 = (1 - e^{-2kp})/(2k):
    exactly the complex image at depth h + 2p. Used to verify the real-space CIM code.
``"free"``: C(k) = 1/k (insulating earth = free space). Used to verify the source spectra.

The fields are sampled on an n x n periodic grid of spacing dx. Sampling the
continuous transform and inverting with the FFT gives the periodic sum of the
true field; with the default 20 480 km period the aliasing error is ~1e-3 of
the peak for an electrojet of 1000 km (see tests).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import MU0

EarthLayers = list[tuple[float, float]]


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpectralGrid:
    """Periodic n x n grid with spacing dx (m). Arrays are indexed [iy, ix]."""

    n: int = 1024
    dx: float = 20_000.0

    def __post_init__(self) -> None:
        if self.n < 8 or self.n % 2:
            raise ValueError("n must be an even integer >= 8")
        if not self.dx > 0:
            raise ValueError("dx must be positive")

    @property
    def period(self) -> float:
        return self.n * self.dx

    def coords(self) -> np.ndarray:
        """1-D coordinate (m) in FFT order: 0, dx, ..., -dx."""
        return np.fft.fftfreq(self.n, d=1.0 / self.period)

    def wavenumbers(self) -> tuple[np.ndarray, np.ndarray]:
        """(KX, KY) in rad/m, each (n, n), FFT order."""
        k1 = 2.0 * np.pi * np.fft.fftfreq(self.n, d=self.dx)
        return np.meshgrid(k1, k1)

    def sorted_coords(self) -> np.ndarray:
        return np.fft.fftshift(self.coords())


# ---------------------------------------------------------------------------
# Source spectra (continuous Fourier transforms, sampled on the grid)
# ---------------------------------------------------------------------------


def u_current_spectrum(grid: SpectralGrid, I0: complex, L: float) -> tuple[np.ndarray, np.ndarray]:
    """Fourier transform of the Fukushima-equivalent U-current (PV98 Fig. 2).

    Line current I0 along +y from (0, -L/2) to (0, L/2), plus radial currents
    converging into (0, -L/2) and diverging from (0, L/2):

        J^_x = -2 I0 sin(k_y L/2) k_x / k^2
        J^_y =  2 I0 sin(k_y L/2) k_x^2 / (k_y k^2)

    so k . J^ = 0. At k = 0 the cell value is the angular average (0, I0 L/2).
    """
    kx, ky = grid.wavenumbers()
    k2 = kx * kx + ky * ky
    two_sin = 2.0 * np.sin(0.5 * ky * L)
    line = L * np.sinc(ky * L / (2.0 * np.pi))  # 2 sin(ky L/2)/ky, = L at ky = 0
    with np.errstate(divide="ignore", invalid="ignore"):
        jx = -I0 * two_sin * kx / k2
        jy = I0 * line * kx * kx / k2
    jx[0, 0] = 0.0
    jy[0, 0] = 0.5 * I0 * L
    return jx.astype(complex), jy.astype(complex)


def stream_function_spectrum(grid: SpectralGrid, psi_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """J^ from the transform of a stream function psi, J = curl(psi z_hat) = (dpsi/dy, -dpsi/dx)."""
    kx, ky = grid.wavenumbers()
    return 1j * ky * psi_hat, -1j * kx * psi_hat


def stream_function_hat(grid: SpectralGrid, jx_hat: np.ndarray, jy_hat: np.ndarray) -> np.ndarray:
    """Inverse of :func:`stream_function_spectrum` for a divergence-free J:
    psi^ = -i (k_y J^_x - k_x J^_y) / k^2, with psi^(0) = 0.

    The uniform (k = 0) part of J, a periodic artefact of order 1/period^2,
    has no periodic stream function and is dropped."""
    kx, ky = grid.wavenumbers()
    k2 = kx * kx + ky * ky
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = -1j * (ky * jx_hat - kx * jy_hat) / k2
    psi[0, 0] = 0.0
    return psi


def ring_current_spectrum(grid: SpectralGrid, I0: complex, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Circular line current I0 of given radius, flowing along +phi (anticlockwise seen in an x-y map).

    psi = I0 inside the ring, 0 outside, so psi^ = I0 2 pi R J1(kR)/k.
    """
    from scipy.special import j1

    kx, ky = grid.wavenumbers()
    k = np.hypot(kx, ky)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi_hat = I0 * 2.0 * np.pi * radius * j1(k * radius) / k
    psi_hat[0, 0] = I0 * np.pi * radius**2
    return stream_function_spectrum(grid, psi_hat)


def sampled_stream_function_spectrum(grid: SpectralGrid, psi_of_xy) -> tuple[np.ndarray, np.ndarray]:
    """J^ for a stream function given as a callable psi(x, y) (A), sampled on the grid."""
    c = grid.coords()
    x, y = np.meshgrid(c, c)
    psi_hat = np.fft.fft2(psi_of_xy(x, y)) * grid.dx**2
    return stream_function_spectrum(grid, psi_hat)


# ---------------------------------------------------------------------------
# Layered earth (TE mode, horizontal wavenumber k)
# ---------------------------------------------------------------------------


def _check_layers(earth_layers: EarthLayers) -> None:
    if not earth_layers:
        raise ValueError("earth_layers must contain at least one layer")
    for rho, thick in earth_layers[:-1]:
        if not (rho > 0 and np.isfinite(thick) and thick > 0):
            raise ValueError("upper layers need rho > 0 and finite positive thickness")
    if not earth_layers[-1][0] > 0:
        raise ValueError("half-space resistivity must be positive")


@dataclass
class _LayerTables:
    gamma: list[np.ndarray]
    refl: list[np.ndarray]  # r_j at the bottom of layer j (unused for the half-space)
    top_ratio: list[np.ndarray]  # E(top of layer j) / E(surface)
    c_surface: np.ndarray
    tops: list[float]
    thick: list[float]
    sigma: list[float]


def _layer_tables(k: np.ndarray, earth_layers: EarthLayers, omega: float) -> _LayerTables:
    """Recursion for C(k) and the depth transfer, in decaying-exponential form (no overflow).

    In layer j, E(s) = alpha [exp(-G s) + r_j exp(-G (2 d_j - s))], s = depth below the layer top,
    r_j = (G_j C_{j+1} - 1)/(G_j C_{j+1} + 1), and C_j = -E/E' at the top
      = (1 + r_j e_j) / (G_j (1 - r_j e_j)),  e_j = exp(-2 G_j d_j).
    """
    _check_layers(earth_layers)
    k = np.asarray(k, dtype=float)
    sigma = [1.0 / rho for rho, _ in earth_layers]
    thick = [float(t) for _, t in earth_layers]
    gamma = [np.sqrt(k * k + 1j * omega * MU0 * s) for s in sigma]
    n = len(earth_layers)
    refl: list[np.ndarray] = [np.zeros_like(gamma[0])] * n
    c_next = 1.0 / gamma[-1]
    for j in range(n - 2, -1, -1):
        g = gamma[j]
        r = (g * c_next - 1.0) / (g * c_next + 1.0)
        e = np.exp(-2.0 * g * thick[j])
        refl[j] = r
        c_next = (1.0 + r * e) / (g * (1.0 - r * e))
    top_ratio = [np.ones_like(gamma[0])]
    for j in range(n - 1):
        g, r, d = gamma[j], refl[j], thick[j]
        top_ratio.append(top_ratio[-1] * np.exp(-g * d) * (1.0 + r) / (1.0 + r * np.exp(-2.0 * g * d)))
    tops = [0.0]
    for t in thick[:-1]:
        tops.append(tops[-1] + t)
    return _LayerTables(gamma, refl, top_ratio, c_next, tops, thick, sigma)


def c_response(k, earth_layers: EarthLayers, T: float) -> np.ndarray:
    """Inductive scale length C(k) (m) of a layered earth; C(0) = Z/(i omega mu0) = p."""
    return _layer_tables(np.asarray(k, dtype=float), earth_layers, 2.0 * np.pi / T).c_surface


def layer_index(earth_layers: EarthLayers, z: float) -> int:
    """Index of the layer containing depth z >= 0 (an interface belongs to the layer below)."""
    if z < 0:
        raise ValueError("depth must be >= 0")
    top = 0.0
    for j, (_, thick) in enumerate(earth_layers[:-1]):
        if z < top + thick:
            return j
        top += thick
    return len(earth_layers) - 1


def conductivity_at(earth_layers: EarthLayers, z: float) -> float:
    return 1.0 / earth_layers[layer_index(earth_layers, z)][0]


def _transfer(tab: _LayerTables, j: int, z: float) -> tuple[np.ndarray, np.ndarray]:
    """t(k, z) = E(k, z)/E(k, 0) and dt/dz for depth z in layer j."""
    g = tab.gamma[j]
    s = z - tab.tops[j]
    if j == len(tab.gamma) - 1:
        t = tab.top_ratio[j] * np.exp(-g * s)
        return t, -g * t
    r, d = tab.refl[j], tab.thick[j]
    den = 1.0 + r * np.exp(-2.0 * g * d)
    down = np.exp(-g * s)
    up = r * np.exp(-g * (2.0 * d - s))
    return tab.top_ratio[j] * (down + up) / den, tab.top_ratio[j] * g * (up - down) / den


def _depth_integral(tab: _LayerTables) -> np.ndarray:
    """sum_j sigma_j integral over layer j of t(k, z) dz (S); equals 1/Z at k = 0."""
    total = np.zeros_like(tab.gamma[0])
    n = len(tab.gamma)
    for j in range(n):
        g = tab.gamma[j]
        if j == n - 1:
            total = total + tab.sigma[j] * tab.top_ratio[j] / g
            continue
        r, d = tab.refl[j], tab.thick[j]
        e1 = np.exp(-g * d)
        integral = ((1.0 - e1) + r * (e1 - e1 * e1)) / (g * (1.0 + r * e1 * e1))
        total = total + tab.sigma[j] * tab.top_ratio[j] * integral
    return total


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


@dataclass
class SpectralFields:
    """Fields of one source at one depth, held as spectra on the grid."""

    grid: SpectralGrid
    depth: float
    e_hat: np.ndarray  # (2, n, n), V m^-1 * m^2
    b_hat: np.ndarray  # (3, n, n), T * m^2
    sigma: float | None = None  # conductivity at this depth (None at/above the surface for 'free')
    k_integrated: np.ndarray | None = field(default=None, repr=False)  # (2, n, n) depth-integrated J^

    def _invert(self, spec: np.ndarray) -> np.ndarray:
        return np.fft.fftshift(np.fft.ifft2(spec, axes=(-2, -1)), axes=(-2, -1)) / self.grid.dx**2

    def on_grid(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(X, Y, B, E) on the sorted grid; B (3, n, n) in T, E (2, n, n) in V/m."""
        c = self.grid.sorted_coords()
        X, Y = np.meshgrid(c, c)
        return X, Y, self._invert(self.b_hat), self._invert(self.e_hat)

    def integrated_current_on_grid(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(X, Y, K) with K = depth-integrated earth current density (2, n, n) in A/m."""
        if self.k_integrated is None:
            raise ValueError("depth-integrated current is only available for a layered earth")
        c = self.grid.sorted_coords()
        X, Y = np.meshgrid(c, c)
        return X, Y, self._invert(self.k_integrated)

    def stream_function_on_grid(self, which: str = "J") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(X, Y, psi) on the sorted grid, with J = (d_y psi, -d_x psi).

        ``which`` = "J": the current density at this depth (psi in A/m);
        "K": the depth-integrated earth current (psi in A). The TE current is
        horizontal and divergence-free, so its streamlines (contours of psi)
        are closed loops. The map from J to psi is real, so Re psi belongs to
        Re J and Im psi to Im J."""
        if which == "J":
            if self.sigma is None:
                raise ValueError("no conductivity at this depth")
            jx, jy = self.sigma * self.e_hat
        elif which == "K":
            if self.k_integrated is None:
                raise ValueError("depth-integrated current is only available for a layered earth")
            jx, jy = self.k_integrated
        else:
            raise ValueError("which must be 'J' or 'K'")
        c = self.grid.sorted_coords()
        X, Y = np.meshgrid(c, c)
        return X, Y, self._invert(stream_function_hat(self.grid, jx, jy))

    def at_points(self, x, y, which: str = "both"):
        """Fields at arbitrary (x, y) points by exact trigonometric (Fourier) interpolation.

        Returns ``(B, E)`` (shapes (3, ...) and (2, ...)), or one of them if
        ``which`` is "B" or "E", or the depth-integrated current for "K".
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        x, y = np.broadcast_arrays(x, y)
        k1 = 2.0 * np.pi * np.fft.fftfreq(self.grid.n, d=self.grid.dx)
        specs = {"B": self.b_hat, "E": self.e_hat, "K": self.k_integrated}
        wanted = ("B", "E") if which == "both" else (which,)
        out = {}
        flat_x, flat_y = x.ravel(), y.ravel()
        uy, inverse = np.unique(flat_y, return_inverse=True)
        phase_y = np.exp(1j * np.outer(uy, k1))  # (n_uy, n)
        phase_x = np.exp(1j * np.outer(flat_x, k1))  # (m, n)
        norm = 1.0 / self.grid.period**2
        for key in wanted:
            spec = specs[key]
            if spec is None:
                raise ValueError(f"{key} not available for this solution")
            comps = []
            for comp in spec:
                rows = phase_y @ comp  # (n_uy, n): sum over ky for each unique y
                vals = np.einsum("mn,mn->m", phase_x, rows[inverse]) * norm
                comps.append(vals.reshape(x.shape))
            out[key] = np.stack(comps)
        if which == "both":
            return out["B"], out["E"]
        return out[which]


def sheet_fields_at_depths(grid: SpectralGrid, jx_hat: np.ndarray, jy_hat: np.ndarray, h: float, T: float,
                           earth_layers: EarthLayers, depths):
    """Exact layered-earth fields of a sheet current at several depths, one
    :class:`SpectralFields` at a time (a generator: each holds about 80 MB at
    n = 1024). The layer recursion is computed once; each depth then costs one
    transfer function, so a depth profile or section is cheap."""
    if not h > 0:
        raise ValueError("source height h must be positive")
    depths = [float(d) for d in depths]
    if any(d < 0 for d in depths):
        raise ValueError("depth must be >= 0 (fields above the surface are not implemented)")
    omega = 2.0 * np.pi / T
    kx, ky = grid.wavenumbers()
    k = np.hypot(kx, ky)
    tab = _layer_tables(k, earth_layers, omega)
    c = tab.c_surface
    decay = np.exp(-k * h)
    g0 = 1.0 / (1.0 + k * c)
    g1 = c * g0
    e_surf = -1j * omega * MU0 * decay * g1 * np.stack([jx_hat, jy_hat])  # same order as before: bitwise results
    k_integrated = e_surf * _depth_integral(tab)
    for depth in depths:
        j = layer_index(earth_layers, depth)
        t, dt = _transfer(tab, j, depth)
        e_hat = e_surf * t
        de_hat = e_surf * dt
        b_hat = np.stack(
            [
                -1j * de_hat[1] / omega,
                1j * de_hat[0] / omega,
                -(kx * e_hat[1] - ky * e_hat[0]) / omega,
            ]
        )
        yield SpectralFields(grid, depth, e_hat, b_hat, 1.0 / earth_layers[j][0], k_integrated)


def solve_sheet(
    grid: SpectralGrid,
    jx_hat: np.ndarray,
    jy_hat: np.ndarray,
    h: float,
    T: float,
    earth_layers: EarthLayers | None = None,
    depth: float = 0.0,
    kernel: str = "layered",
    p: complex | None = None,
) -> SpectralFields:
    """Fields at depth ``depth`` (m, >= 0) of a horizontal sheet current at height ``h``.

    ``kernel`` is "layered" (exact; needs ``earth_layers``), "cim" (needs
    ``p``; surface only) or "free" (insulating earth; surface B only).
    """
    if not h > 0:
        raise ValueError("source height h must be positive")
    if depth < 0:
        raise ValueError("depth must be >= 0 (fields above the surface are not implemented)")
    omega = 2.0 * np.pi / T
    kx, ky = grid.wavenumbers()
    k = np.hypot(kx, ky)
    decay = np.exp(-k * h)
    k_integrated = None
    sigma = None

    if kernel == "layered":
        if earth_layers is None:
            raise ValueError("kernel 'layered' needs earth_layers")
        return next(sheet_fields_at_depths(grid, jx_hat, jy_hat, h, T, earth_layers, [depth]))

    if depth != 0.0:
        raise ValueError(f"kernel {kernel!r} gives surface fields only")
    if kernel == "cim":
        if p is None:
            raise ValueError("kernel 'cim' needs p")
        img = np.exp(-2.0 * k * p)
        g0 = 0.5 * (1.0 + img)
        with np.errstate(divide="ignore", invalid="ignore"):
            g1 = (1.0 - img) / (2.0 * k)
        g1[0, 0] = p
    elif kernel == "free":
        g0 = np.full_like(k, 0.5, dtype=complex)
        with np.errstate(divide="ignore"):
            g1 = 1.0 / (2.0 * k) + 0j
        g1[0, 0] = 0.0  # E of an open sheet is defined only up to a constant; B is unaffected
    else:
        raise ValueError(f"unknown kernel {kernel!r}")
    e_hat = -1j * omega * MU0 * decay * g1 * np.stack([jx_hat, jy_hat])
    b_hat = np.stack(
        [
            MU0 * decay * g0 * jy_hat,
            -MU0 * decay * g0 * jx_hat,
            -(kx * e_hat[1] - ky * e_hat[0]) / omega,
        ]
    )
    return SpectralFields(grid, 0.0, e_hat, b_hat, sigma, k_integrated)
