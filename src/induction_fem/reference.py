"""Analytic references for the FEM feasibility study.

Everything here is closed form or a one-dimensional wavenumber integral. It is
written independently of :mod:`induction_fem.fem1d` and
:mod:`induction_fem.fem2d` (it imports nothing from them), so it can be used
to test them.

Conventions (as in :mod:`return_current`): time dependence ``exp(+i w t)``,
``z`` positive **down**, ``z = 0`` at the surface, quasi-static, ``mu = mu0``.
Coordinates ``(x, y, z)`` are right-handed with ``z`` down. Faraday's law for
``E = E_x(y, z) x`` gives

    dE_x/dz = -i w B_y ,        dE_x/dy = +i w B_z .

Layered earth, TE mode, horizontal wavenumber ``k >= 0``:

    -E'' + (k^2 + i w mu0 sigma(z)) E = 0,     Gamma_j = sqrt(k^2 + i w mu0 sigma_j)

C-response ``C(k) = -E(0)/E'(0)`` from the standard recursion (Weidelt 1972;
Schmucker 1970)::

    C_N = 1 / Gamma_N
    C_j = [Gamma_j C_{j+1} + tanh(Gamma_j d_j)] / (Gamma_j [1 + Gamma_j C_{j+1} tanh(Gamma_j d_j)])

and the plane-wave image depth ``p = C(0) = Z / (i w mu0)``.

Line current ``I`` along ``+x`` at height ``h`` (at ``y = 0, z = -h``), in the
wavenumber domain (``E(y) = (1/pi) int_0^inf E^(k) cos(k y) dk``)::

    E^_x(k, 0) = -i w mu0 I exp(-k h) C(k) / (1 + k C(k))
    B^_y(k, 0) = -mu0 I exp(-k h) / (1 + k C(k))

and the complex-image method (CIM; Thomson & Weaver 1975, Boteler & Pirjola
1998) replaces the earth by a perfect conductor at depth ``p``::

    E_x(y, 0) = -i w (mu0 I / 2 pi) ln(r_img / r_src),
    r_src = sqrt(y^2 + h^2),   r_img = sqrt(y^2 + (h + 2p)^2).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MU0 = 4.0e-7 * np.pi
"""Permeability of free space (H/m); identical to ``return_current``'s value."""


# ============================================================ layered earth
@dataclass(frozen=True)
class LayeredEarth:
    """A 1-D earth: ``rho[j]`` (ohm m) for layers ``j = 0..N-1`` (the last is the
    half-space) and ``thickness[j]`` (m) for the ``N - 1`` finite layers."""

    rho: tuple[float, ...]
    thickness: tuple[float, ...] = field(default_factory=tuple)
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "rho", tuple(float(r) for r in self.rho))
        object.__setattr__(self, "thickness", tuple(float(d) for d in self.thickness))
        if len(self.rho) < 1:
            raise ValueError("need at least one layer")
        if len(self.thickness) != len(self.rho) - 1:
            raise ValueError("need len(thickness) == len(rho) - 1")
        if any(r <= 0 for r in self.rho):
            raise ValueError("resistivities must be positive")
        if any(d <= 0 for d in self.thickness):
            raise ValueError("layer thicknesses must be positive")

    @property
    def sigma(self) -> np.ndarray:
        return 1.0 / np.asarray(self.rho)

    @property
    def interfaces(self) -> np.ndarray:
        """Depths (m) of the tops of layers 1..N-1 (the internal interfaces)."""
        return np.cumsum(self.thickness)

    @property
    def n_layers(self) -> int:
        return len(self.rho)

    def sigma_at(self, z: np.ndarray | float) -> np.ndarray:
        """Conductivity (S/m) at depth ``z`` (m); 0 in the air (z < 0). A point
        exactly on an interface is given the conductivity of the layer below."""
        z = np.asarray(z, dtype=float)
        idx = np.searchsorted(self.interfaces, z, side="right")
        out = self.sigma[idx]
        return np.where(z < 0, 0.0, out)

    @classmethod
    def two_layer(cls, rho1: float, rho2: float, d: float, name: str = "") -> "LayeredEarth":
        return cls((rho1, rho2), (d,), name)

    @classmethod
    def from_case(cls, case) -> "LayeredEarth":
        """From a :class:`return_current.cases.EarthCase` (rho1 over rho2 below d)."""
        return cls((case.rho1, case.rho2), (case.d,), case.name)

    def with_top_layer(self, rho: float, d: float, name: str = "") -> "LayeredEarth":
        """Replace the top ``d`` metres by material of resistivity ``rho``
        (e.g. an ocean). ``d`` must be shallower than the first interface."""
        if self.thickness and d >= self.thickness[0]:
            raise ValueError("new top layer must be thinner than the existing first layer")
        thick = (d,) + ((self.thickness[0] - d,) + self.thickness[1:] if self.thickness else ())
        return LayeredEarth((rho,) + self.rho, thick, name or self.name)


def pv98_earth() -> LayeredEarth:
    """Three-layer model of Pirjola & Viljanen (1998): 20 km of 100 ohm m,
    30 km of 2000 ohm m, then a 50 ohm m half-space."""
    return LayeredEarth((100.0, 2000.0, 50.0), (20e3, 30e3), "PV98")


def omega_of(T: float) -> float:
    return 2.0 * np.pi / T


# ============================================================ 1-D responses
def gamma(k: np.ndarray | float, omega: float, sigma: float) -> np.ndarray:
    """Principal root sqrt(k^2 + i w mu0 sigma) (Re >= 0)."""
    k = np.asarray(k, dtype=float)
    return np.sqrt(k * k + 1j * omega * MU0 * sigma + 0j)


def _tanh(x: np.ndarray) -> np.ndarray:
    """tanh for Re(x) >= 0 that does not overflow for large Re(x)."""
    q = np.exp(-2.0 * x)
    return (1.0 - q) / (1.0 + q)


def c_response(k: np.ndarray | float, T: float, earth: LayeredEarth) -> np.ndarray:
    """C-response C(k) = -E(0)/E'(0) (m) of a layered earth, vectorized over k."""
    omega = omega_of(T)
    k = np.asarray(k, dtype=float)
    sig = earth.sigma
    C = 1.0 / gamma(k, omega, sig[-1])
    for j in range(earth.n_layers - 2, -1, -1):
        g = gamma(k, omega, sig[j])
        t = _tanh(g * earth.thickness[j])
        gc = g * C
        C = (gc + t) / (g * (1.0 + gc * t))
    return C


def image_depth(T: float, earth: LayeredEarth) -> complex:
    """Plane-wave complex image depth p = C(0) = Z / (i w mu0) (m)."""
    return complex(c_response(0.0, T, earth))


def _layer_c_values(k: float, T: float, earth: LayeredEarth) -> list[complex]:
    """C at the top of every layer (list of N complex numbers), for one k."""
    omega = omega_of(T)
    sig = earth.sigma
    Cs = [complex(1.0 / gamma(k, omega, sig[-1]))]
    for j in range(earth.n_layers - 2, -1, -1):
        g = complex(gamma(k, omega, sig[j]))
        t = complex(_tanh(np.asarray(g * earth.thickness[j])))
        gc = g * Cs[0]
        Cs.insert(0, (gc + t) / (g * (1.0 + gc * t)))
    return Cs


def layered_profile(k: float, T: float, earth: LayeredEarth, z: np.ndarray, H0: complex = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """E(z) and E'(z) of the TE mode at wavenumber ``k`` for E'(0) = -i w mu0 H0.

    In layer j (top at z_j, thickness d_j) the field is written with the
    reflection coefficient r_j = (Gamma C_{j+1} - 1)/(Gamma C_{j+1} + 1) at its
    base, E = E_top (e^{-Gamma s} + r e^{-Gamma (2 d - s)}) / (1 + r e^{-2 Gamma d}),
    which never overflows. At k = 0 and H0 the surface field, this is the
    plane-wave solution of :mod:`return_current` for any number of layers.
    """
    omega = omega_of(T)
    z = np.asarray(z, dtype=float)
    sig = earth.sigma
    Cs = _layer_c_values(k, T, earth)
    tops = np.concatenate([[0.0], earth.interfaces])
    E_top = Cs[0] * 1j * omega * MU0 * H0  # E(0) = -C E'(0)
    E = np.zeros(z.shape, dtype=complex)
    dE = np.zeros(z.shape, dtype=complex)
    for j in range(earth.n_layers):
        g = complex(gamma(k, omega, sig[j]))
        lo = tops[j]
        last = j == earth.n_layers - 1
        hi = np.inf if last else tops[j + 1]
        mask = (z >= lo) & (z <= hi) if last else (z >= lo) & (z < hi)
        s = z[mask] - lo
        if last:
            E[mask] = E_top * np.exp(-g * s)
            dE[mask] = -g * E[mask]
        else:
            d = earth.thickness[j]
            gc = g * Cs[j + 1]
            r = (gc - 1.0) / (gc + 1.0)
            den = 1.0 + r * np.exp(-2.0 * g * d)
            E[mask] = E_top * (np.exp(-g * s) + r * np.exp(-g * (2 * d - s))) / den
            dE[mask] = -g * E_top * (np.exp(-g * s) - r * np.exp(-g * (2 * d - s))) / den
            E_top = E_top * np.exp(-g * d) * (1.0 + r) / den
    return E, dE


def layer_currents(k: np.ndarray | float, T: float, earth: LayeredEarth, dE0: np.ndarray | complex) -> np.ndarray:
    """Depth-integrated current sigma_j * int E dz in each layer, for surface
    gradient E'(0) = ``dE0`` (array over k). Returns shape (N, len(k)).

    Closed form per layer: int_0^d E ds = E_top (1 - e^{-Gamma d})(1 + r e^{-Gamma d}) /
    (Gamma (1 + r e^{-2 Gamma d})), and E_top / Gamma for the half-space.
    """
    omega = omega_of(T)
    k = np.atleast_1d(np.asarray(k, dtype=float))
    dE0 = np.broadcast_to(np.asarray(dE0, dtype=complex), k.shape)
    sig = earth.sigma
    # C at the top of each layer, vectorized over k
    Cs = [1.0 / gamma(k, omega, sig[-1])]
    for j in range(earth.n_layers - 2, -1, -1):
        g = gamma(k, omega, sig[j])
        t = _tanh(g * earth.thickness[j])
        gc = g * Cs[0]
        Cs.insert(0, (gc + t) / (g * (1.0 + gc * t)))
    E_top = -Cs[0] * dE0
    out = np.zeros((earth.n_layers, k.size), dtype=complex)
    for j in range(earth.n_layers):
        g = gamma(k, omega, sig[j])
        if j == earth.n_layers - 1:
            out[j] = sig[j] * E_top / g
            break
        d = earth.thickness[j]
        gc = g * Cs[j + 1]
        r = (gc - 1.0) / (gc + 1.0)
        e1 = np.exp(-g * d)
        den = 1.0 + r * e1 * e1
        out[j] = sig[j] * E_top * (-np.expm1(-g * d)) * (1.0 + r * e1) / (g * den)
        E_top = E_top * e1 * (1.0 + r) / den
    return out


# ================================================ line current: wavenumber domain
@dataclass(frozen=True)
class LineSource:
    """Infinite line current ``I`` (A) along +x at height ``h`` (m) above y = ``y0``."""

    h: float = 110e3
    I: float = 1e6
    y0: float = 0.0


def line_source_spectra(k: np.ndarray, T: float, earth: LayeredEarth, src: LineSource) -> dict[str, np.ndarray]:
    """Exact surface spectra at wavenumbers ``k > 0`` (source at y = 0):
    E^_x(k, 0), B^_y(k, 0) and the depth-integrated earth current K^(k)."""
    omega = omega_of(T)
    k = np.asarray(k, dtype=float)
    C = c_response(k, T, earth)
    att = np.exp(-k * src.h) / (1.0 + k * C)
    dE0 = 1j * omega * MU0 * src.I * att  # E'(0); E(0) = -C E'(0)
    return {
        "E": -C * dE0,
        "By": -MU0 * src.I * att,
        "K": layer_currents(k, T, earth, dE0).sum(axis=0),
        "K_layers": layer_currents(k, T, earth, dE0),
        "C": C,
    }


def cim_spectra(k: np.ndarray, T: float, p: complex, src: LineSource) -> dict[str, np.ndarray]:
    """Wavenumber-domain form of the CIM fields (k > 0), used to subtract the
    slowly decaying part of the exact integrands."""
    omega = omega_of(T)
    k = np.asarray(k, dtype=float)
    a = src.h + p
    return {
        "E": -(1j * omega * MU0 * src.I / (2.0 * k)) * np.exp(-k * src.h) * (-np.expm1(-2.0 * k * p)),
        "By": -0.5 * MU0 * src.I * (np.exp(-k * src.h) + np.exp(-k * (src.h + 2.0 * p))),
        "K": -src.I * np.exp(-k * a),
    }


def _gl_panels(k_max: float, panel: float, order: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre nodes and weights on [0, k_max]."""
    n = max(1, int(np.ceil(k_max / panel)))
    edges = np.linspace(0.0, k_max, n + 1)
    x, w = np.polynomial.legendre.leggauss(order)
    mid = 0.5 * (edges[1:] + edges[:-1])[:, None]
    half = 0.5 * np.diff(edges)[:, None]
    return (mid + half * x).ravel(), (half * w).ravel()


def _k_grid(src: LineSource, y_max: float, k_decay: float = 45.0) -> tuple[np.ndarray, np.ndarray]:
    k_max = k_decay / src.h
    panel = min(np.pi / (2.0 * max(y_max, src.h)), 0.25 / src.h)
    return _gl_panels(k_max, panel)


# ============================================================ line current: space
def cim_surface_fields(y: np.ndarray, T: float, p: complex, src: LineSource) -> dict[str, np.ndarray]:
    """CIM surface fields E_x (V/m), B_y and B_z (T) of a line current over an
    earth of complex image depth ``p`` (Boteler & Pirjola 1998)."""
    omega = omega_of(T)
    yy = np.asarray(y, dtype=float) - src.y0
    h, a2 = src.h, src.h + 2.0 * p
    rs2 = yy * yy + h * h
    ri2 = yy * yy + a2 * a2
    c = MU0 * src.I / (2.0 * np.pi)
    return {
        "E": -1j * omega * c * 0.5 * np.log(ri2 / rs2),
        "By": -c * (h / rs2 + a2 / ri2),
        "Bz": c * yy * (1.0 / rs2 - 1.0 / ri2),
    }


def line_source_surface_fields(
    y: np.ndarray, T: float, earth: LayeredEarth, src: LineSource, subtract_cim: bool = True
) -> dict[str, np.ndarray]:
    """Exact surface E_x (V/m), B_y and B_z (T) by the cosine/sine transform.

    With ``subtract_cim`` (default) the CIM spectra are subtracted from the
    integrands and the CIM fields added back in closed form; the remainder
    decays fast in y, so the quadrature is accurate at any |y|. With
    ``subtract_cim=False`` the raw integrals are evaluated (a cross-check).
    """
    omega = omega_of(T)
    yy = np.asarray(y, dtype=float) - src.y0
    k, w = _k_grid(src, float(np.max(np.abs(yy))) if yy.size else src.h)
    s = line_source_spectra(k, T, earth, src)
    Eh, Byh = s["E"], s["By"]
    out = {"E": np.zeros(yy.shape, complex), "By": np.zeros(yy.shape, complex), "Bz": np.zeros(yy.shape, complex)}
    if subtract_cim:
        p = image_depth(T, earth)
        c = cim_spectra(k, T, p, src)
        Eh, Byh = Eh - c["E"], Byh - c["By"]
        out = {key: val.astype(complex) for key, val in cim_surface_fields(yy + src.y0, T, p, src).items()}
    cos = np.cos(np.outer(yy, k))
    sin = np.sin(np.outer(yy, k))
    out["E"] = out["E"] + cos @ (w * Eh) / np.pi
    out["By"] = out["By"] + cos @ (w * Byh) / np.pi
    # B_z = (1/(i w)) dE/dy = -(1/(i w pi)) int k E^ sin(k y) dk
    out["Bz"] = out["Bz"] - sin @ (w * k * Eh) / (1j * omega * np.pi)
    return out


def cim_sheet_current(y: np.ndarray, p: complex, src: LineSource) -> np.ndarray:
    """CIM depth-integrated earth current (A/m): the surface current on the
    perfect conductor at depth p, K(y) = -(I/pi) (h + p) / (y^2 + (h + p)^2)."""
    yy = np.asarray(y, dtype=float) - src.y0
    a = src.h + p
    return -(src.I / np.pi) * a / (yy * yy + a * a)


def sheet_current(y: np.ndarray, T: float, earth: LayeredEarth, src: LineSource) -> np.ndarray:
    """Exact depth-integrated earth current K(y) = int_0^inf J(y, z) dz (A/m)."""
    yy = np.asarray(y, dtype=float) - src.y0
    p = image_depth(T, earth)
    k, w = _k_grid(src, float(np.max(np.abs(yy))) if yy.size else src.h)
    diff = line_source_spectra(k, T, earth, src)["K"] - cim_spectra(k, T, p, src)["K"]
    return cim_sheet_current(yy + src.y0, p, src) + np.cos(np.outer(yy, k)) @ (w * diff) / np.pi


def cim_return_fraction(Y: np.ndarray, p: complex, src: LineSource) -> np.ndarray:
    """CIM fraction of the return current within |y - y0| < Y: (2/pi) arctan(Y/(h+p))."""
    return (2.0 / np.pi) * np.arctan(np.asarray(Y, dtype=float) / (src.h + p))


def return_fraction(Y: np.ndarray, T: float, earth: LayeredEarth, src: LineSource) -> np.ndarray:
    """Exact fraction int_{-Y}^{Y} K dy / (-I) of the earth current that flows
    within |y - y0| < Y (complex: real part in phase with the source)."""
    Y = np.atleast_1d(np.asarray(Y, dtype=float))
    p = image_depth(T, earth)
    k, w = _k_grid(src, float(np.max(Y)))
    diff = line_source_spectra(k, T, earth, src)["K"] - cim_spectra(k, T, p, src)["K"]
    corr = (2.0 * np.sin(np.outer(Y, k)) / k) @ (w * diff) / np.pi
    return cim_return_fraction(Y, p, src) + corr / (-src.I)


def total_earth_current(T: float, earth: LayeredEarth, src: LineSource) -> complex:
    """Exact laterally and depth-integrated earth current: K^(k -> 0) = -I."""
    k = np.array([1e-12 / src.h])
    return complex(line_source_spectra(k, T, earth, src)["K"][0])
