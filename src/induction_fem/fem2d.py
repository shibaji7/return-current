"""2-D finite elements for E-polarization (TE) induction by a line current.

An infinite line current ``I`` along +x at height ``h`` (``y = y_s``,
``z = -h``; z positive down) drives E = E_x(y, z) x over an earth whose
conductivity sigma(y, z) may vary laterally, under insulating air:

    div grad E_x - i w mu0 sigma E_x = i w mu0 I delta(y - y_s) delta(z + h).

Weak form (E = 0 on the outer box, which is therefore a perfect conductor):

    int grad v . grad E + i w mu0 int sigma v E = -i w mu0 I v(y_s, -h).

Discretisation: bilinear Q1 elements on a tensor-product mesh, graded
geometrically away from the source, the surface, the layer interfaces and
any coast, out to a box of half-width ``R`` (thousands of km). sigma is
constant in each element; mesh lines lie on every interface, so element
integrals are exact. Assembled with :mod:`scipy.sparse`, solved with
``spsolve`` (SuperLU).

Post-processing (all exact for the bilinear field): surface E_x, B_y and
B_z (Faraday: dE_x/dz = -i w B_y, dE_x/dy = i w B_z), the induced current per
element, its lateral distribution, depth centroid and regional totals.

Conventions: exp(+i w t), z down, quasi-static, mu = mu0.
"""
from __future__ import annotations

import ctypes
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .reference import MU0, LayeredEarth, LineSource

# ------------------------------------------------------------- conductivity models
_K = np.array([[1.0, -1.0], [-1.0, 1.0]])
_M = np.array([[2.0, 1.0], [1.0, 2.0]]) / 6.0
_KM = np.kron(_K, _M)  # d/dy part  (local node l = 2*a_y + b_z)
_MK = np.kron(_M, _K)  # d/dz part
_MM = np.kron(_M, _M)


@dataclass(frozen=True)
class LayeredModel:
    """Laterally uniform (1-D) earth under insulating air."""

    earth: LayeredEarth

    def sigma(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return self.earth.sigma_at(z) * np.ones_like(y)

    @property
    def z_lines(self) -> list[float]:
        return list(self.earth.interfaces)

    @property
    def y_lines(self) -> list[float]:
        return []

    def surface_materials(self) -> list[float]:
        return [float(self.earth.sigma[0])]

    def interface_sigmas(self) -> list[tuple[float, float, float]]:
        s = self.earth.sigma
        return [(float(zi), float(s[j]), float(s[j + 1])) for j, zi in enumerate(self.earth.interfaces)]


@dataclass(frozen=True)
class CoastModel:
    """Ocean of resistivity ``ocean_rho`` and depth ``ocean_depth`` occupying
    the top of a layered earth for y < ``coast_y`` (land for y > coast_y). The
    sea surface and land surface are both at z = 0; the ocean replaces the top
    ``ocean_depth`` of the first layer, so deeper structure is laterally uniform."""

    earth: LayeredEarth
    ocean_rho: float = 0.3
    ocean_depth: float = 4e3
    coast_y: float = 0.0

    def __post_init__(self) -> None:
        if self.earth.n_layers > 1 and self.ocean_depth >= self.earth.interfaces[0]:
            raise ValueError("ocean must be shallower than the first interface")

    def sigma(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        base = self.earth.sigma_at(z) * np.ones_like(y)
        sea = (y < self.coast_y) & (z >= 0) & (z < self.ocean_depth)
        return np.where(sea, 1.0 / self.ocean_rho, base)

    def ocean_mask(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (y < self.coast_y) & (z >= 0) & (z < self.ocean_depth)

    @property
    def z_lines(self) -> list[float]:
        return [self.ocean_depth] + list(self.earth.interfaces)

    @property
    def y_lines(self) -> list[float]:
        return [self.coast_y]

    def surface_materials(self) -> list[float]:
        return [float(self.earth.sigma[0]), 1.0 / self.ocean_rho]

    def interface_sigmas(self) -> list[tuple[float, float, float]]:
        s = self.earth.sigma
        out = [(self.ocean_depth, 1.0 / self.ocean_rho, float(s[0]))]
        out += [(float(zi), float(s[j]), float(s[j + 1])) for j, zi in enumerate(self.earth.interfaces)]
        return out


@dataclass(frozen=True)
class ShelfModel:
    """A coast with a continental shelf: sea water of resistivity ``ocean_rho``
    for y < ``coast_y``, its depth set by ``steps``, a tuple of
    (distance offshore where the step starts (m), water depth (m)) increasing
    in both. The first step starts at the coastline. Each step's water replaces
    the top of the first earth layer, so deeper structure is laterally uniform.

    The slope is a staircase, so every interface lies on a mesh line and the
    element integrals stay exact. ``CoastModel`` is the one-step case."""

    earth: LayeredEarth
    steps: tuple[tuple[float, float], ...]
    ocean_rho: float = 0.3
    coast_y: float = 0.0

    def __post_init__(self) -> None:
        starts = [float(a) for a, _ in self.steps]
        depths = [float(d) for _, d in self.steps]
        if not self.steps or starts[0] != 0.0:
            raise ValueError("the first step must start at the coastline (distance 0)")
        if any(b <= a for a, b in zip(starts[:-1], starts[1:])) or any(b <= a for a, b in zip(depths[:-1], depths[1:])):
            raise ValueError("step distances and water depths must both increase")
        if depths[0] <= 0:
            raise ValueError("water depths must be positive")
        if self.earth.n_layers > 1 and depths[-1] >= self.earth.interfaces[0]:
            raise ValueError("the ocean must be shallower than the first interface")

    def water_depth(self, y: np.ndarray) -> np.ndarray:
        """Water depth (m) at ``y``; 0 on land."""
        y = np.asarray(y, dtype=float)
        off = self.coast_y - y
        depth = np.zeros(y.shape)
        for start, d in self.steps:
            depth = np.where(off > start, d, depth)
        return depth

    def ocean_mask(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (z >= 0) & (z < self.water_depth(y))

    def sigma(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        base = self.earth.sigma_at(z) * np.ones_like(y)
        return np.where(self.ocean_mask(y, z), 1.0 / self.ocean_rho, base)

    @property
    def z_lines(self) -> list[float]:
        return [float(d) for _, d in self.steps] + list(self.earth.interfaces)

    @property
    def y_lines(self) -> list[float]:
        """The coastline first (``Coupled25DSolution.coast_current`` uses it), then the step edges."""
        return [self.coast_y - float(a) for a, _ in self.steps]

    @property
    def z_caps(self) -> list[tuple[float, float, float]]:
        """At least two element rows in the shallowest water."""
        d0 = float(self.steps[0][1])
        return [(0.0, d0, 0.5 * d0)]

    def surface_materials(self) -> list[float]:
        return [float(self.earth.sigma[0]), 1.0 / self.ocean_rho]

    def interface_sigmas(self) -> list[tuple[float, float, float]]:
        s = self.earth.sigma
        out = [(float(d), 1.0 / self.ocean_rho, float(s[0])) for _, d in self.steps]
        out += [(float(zi), float(s[j]), float(s[j + 1])) for j, zi in enumerate(self.earth.interfaces)]
        return out


def shelf_steps(d_shelf: float = 200.0, width: float = 100e3, slope_width: float = 50e3, d_ocean: float = 4e3,
                n_steps: int = 4) -> tuple[tuple[float, float], ...]:
    """Steps for :class:`ShelfModel`: a flat shelf ``d_shelf`` deep and ``width``
    wide, a slope of ``n_steps`` equal steps over ``slope_width`` at the mid-depths
    of equal depth intervals, then the deep ocean. ``width = 0`` gives a slope
    from the coastline; ``slope_width = 0`` a vertical shelf edge."""
    out = [(0.0, d_shelf)] if width > 0 else []
    if slope_width > 0 and n_steps > 0:
        edges = np.linspace(d_shelf, d_ocean, n_steps + 1)
        for i in range(n_steps):
            out.append((width + i * slope_width / n_steps, float(0.5 * (edges[i] + edges[i + 1]))))
        out.append((width + slope_width, d_ocean))
    else:
        out.append((width, d_ocean))
    return tuple(out)


# ------------------------------------------------------------------ graded axes
def graded_axis(
    lo: float,
    hi: float,
    breakpoints: list[float],
    features: list[tuple[float, float]],
    growth: float,
    caps: list[tuple[float, float, float]] = (),
) -> np.ndarray:
    """Nodes on [lo, hi] including every breakpoint, with local spacing

        h(s) = min( min_f [h_f + growth |s - s_f|],  min_c [h_c + growth dist(s, [a_c, b_c])] )

    i.e. spacing ``h_f`` at each feature point and geometric growth (ratio
    about 1 + growth) away from it; ``caps`` hold the spacing at most ``h_c``
    over an interval [a_c, b_c]. Between consecutive breakpoints the nodes are
    equally spaced in the stretched coordinate u = int ds / h(s).
    """
    pts = sorted({float(lo), float(hi), *[float(b) for b in breakpoints if lo < b < hi]})

    def spacing(s: np.ndarray) -> np.ndarray:
        h = np.full(s.shape, np.inf)
        for sf, hf in features:
            h = np.minimum(h, hf + growth * np.abs(s - sf))
        for a, b, hc in caps:
            dist = np.maximum(0.0, np.maximum(a - s, s - b))
            h = np.minimum(h, hc + growth * dist)
        return h

    nodes = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        # integrate 1/h on a fine sample that itself follows h
        s, samples = a, [a]
        while s < b:
            s = min(b, s + 0.05 * float(spacing(np.array([s]))[0]))
            samples.append(s)
        s_arr = np.array(samples)
        inv = 1.0 / spacing(s_arr)
        u = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(s_arr))])
        n = max(1, int(np.ceil(u[-1] - 1e-9)))
        nodes.extend(np.interp(np.linspace(0.0, u[-1], n + 1)[1:], u, s_arr)[:-1])
        nodes.append(b)
    return np.array(nodes)


def _skin(T: float, sigma: float) -> float:
    return float(np.sqrt(2.0 / (2.0 * np.pi / T * MU0 * sigma)))


@dataclass
class MeshSpec:
    """Mesh controls. Lengths in metres.

    ``R``: outer box half-width (also its height into the air and depth into
    the earth). ``Y_prof``/``h_prof``: spacing cap over |y| <= Y_prof (the
    profile region). ``n_skin``: elements per skin depth at the surface and at
    interfaces. ``h_src``: spacing at the source (default h/40). ``growth``:
    geometric growth rate. ``refine``: bisect every element this many times.
    """

    R: float = 2.0e7
    Y_prof: float = 1.2e6
    h_prof: float = 10e3
    n_skin: float = 4.0
    h_src: float | None = None
    h_surf_max: float | None = None
    growth: float = 0.2
    refine: int = 0


def build_mesh(model, T: float, src: LineSource, spec: MeshSpec | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Tensor-product node coordinates (y, z) for ``model`` and ``src``."""
    spec = spec or MeshSpec()
    h_src = spec.h_src or src.h / 40.0
    h_surf = min(_skin(T, s) for s in model.surface_materials()) / spec.n_skin
    h_surf = min(h_surf, spec.h_surf_max or src.h / 20.0)
    # z (positive down): air above, earth below
    z_feat = [(-src.h, h_src), (0.0, h_surf)]
    for zi, s_above, s_below in model.interface_sigmas():
        z_feat.append((zi, min(_skin(T, s_above), _skin(T, s_below)) / spec.n_skin))
    z = graded_axis(-spec.R, spec.R, [-src.h, 0.0, *model.z_lines], z_feat, spec.growth,
                    caps=getattr(model, "z_caps", []))
    # y: source, coast, profile region
    y_feat = [(src.y0, min(h_src, spec.h_prof))]
    for yc in model.y_lines:
        # E_x is continuous across a coast but the ocean edge carries a current strip about one
        # ocean skin depth wide; resolve it twice as finely as the surface.
        y_feat.append((yc, 0.5 * h_surf))
    y = graded_axis(
        -spec.R, spec.R, [src.y0, *model.y_lines], y_feat, spec.growth, caps=[(-spec.Y_prof, spec.Y_prof, spec.h_prof)]
    )
    from .fem1d import refine  # local import keeps fem2d free of fem1d at import time

    return refine(y, spec.refine), refine(z, spec.refine)


# ------------------------------------------------------------------- solution
@dataclass
class FEM2DSolution:
    """Nodal E_x on the tensor mesh, ``E[iy, iz]``, plus element conductivities."""

    model: object
    T: float
    src: LineSource
    y: np.ndarray
    z: np.ndarray
    sigma: np.ndarray  # (ny-1, nz-1)
    E: np.ndarray  # (ny, nz)
    n_unknowns: int = 0
    info: dict = field(default_factory=dict)

    @property
    def omega(self) -> float:
        return 2.0 * np.pi / self.T

    @property
    def iz0(self) -> int:
        return int(np.flatnonzero(self.z == 0.0)[0])

    @property
    def yc(self) -> np.ndarray:
        return 0.5 * (self.y[1:] + self.y[:-1])

    @property
    def zc(self) -> np.ndarray:
        return 0.5 * (self.z[1:] + self.z[:-1])

    # --------------------------------------------------------- surface fields
    def surface_E(self) -> np.ndarray:
        return self.E[:, self.iz0]

    def surface_By(self) -> np.ndarray:
        """B_y(y, 0) = -dE/dz / (i w), from a second-order one-sided difference
        on the air side (E is harmonic there, and B_y is continuous at z = 0)."""
        i = self.iz0
        z0, z1, z2 = self.z[i], self.z[i - 1], self.z[i - 2]
        # derivative at z0 of the quadratic through (z0, z1, z2)
        w0 = (2 * z0 - z1 - z2) / ((z0 - z1) * (z0 - z2))
        w1 = (z0 - z2) / ((z1 - z0) * (z1 - z2))
        w2 = (z0 - z1) / ((z2 - z0) * (z2 - z1))
        dEdz = w0 * self.E[:, i] + w1 * self.E[:, i - 1] + w2 * self.E[:, i - 2]
        return -dEdz / (1j * self.omega)

    def surface_Bz(self) -> np.ndarray:
        """B_z(y, 0) = dE/dy / (i w) (second-order differences on the graded y)."""
        return np.gradient(self.surface_E(), self.y, edge_order=2) / (1j * self.omega)

    # --------------------------------------------------------------- currents
    def element_currents(self) -> np.ndarray:
        """int_e sigma E dy dz for every element (A): exact for bilinear E."""
        hy, hz = np.diff(self.y), np.diff(self.z)
        Em = 0.25 * (self.E[:-1, :-1] + self.E[1:, :-1] + self.E[:-1, 1:] + self.E[1:, 1:])
        return self.sigma * Em * hy[:, None] * hz[None, :]

    def total_earth_current(self, mask: np.ndarray | None = None) -> complex:
        """Induced current through the x-normal plane (A), optionally only over
        the elements where ``mask`` (shape of ``sigma``) is true."""
        I = self.element_currents()
        return complex(I.sum() if mask is None else I[mask].sum())

    def element_mask(self, fn) -> np.ndarray:
        """Boolean element mask from ``fn(yc, zc)`` evaluated at element centres."""
        Y, Z = np.meshgrid(self.yc, self.zc, indexing="ij")
        return np.asarray(fn(Y, Z), dtype=bool)

    def sheet_current(self) -> tuple[np.ndarray, np.ndarray]:
        """Depth-integrated current K(y) (A/m) at element-column centres."""
        return self.yc, self.element_currents().sum(axis=1) / np.diff(self.y)

    def return_fraction(self, Y: np.ndarray, about: float | None = None) -> np.ndarray:
        """Fraction of the total earth current inside |y - about| < Y
        (``about`` defaults to the source position), normalised by -I."""
        about = self.src.y0 if about is None else about
        cum = np.concatenate([[0.0], np.cumsum(self.element_currents().sum(axis=1))])
        Y = np.asarray(Y, dtype=float)
        inside = np.interp(about + Y, self.y, cum.real) + 1j * np.interp(about + Y, self.y, cum.imag)
        inside -= np.interp(about - Y, self.y, cum.real) + 1j * np.interp(about - Y, self.y, cum.imag)
        return inside / (-self.src.I)

    def depth_centroid(self, mask: np.ndarray | None = None) -> complex:
        """int z J / int J over the earth (or the masked elements)."""
        hy = np.diff(self.y)
        z0, z1 = self.z[:-1][None, :], self.z[1:][None, :]
        Et = 0.5 * (self.E[:-1, :-1] + self.E[1:, :-1])
        Eb = 0.5 * (self.E[:-1, 1:] + self.E[1:, 1:])
        zE = (z1 - z0) / 6.0 * (z0 * (2 * Et + Eb) + z1 * (Et + 2 * Eb))
        num = self.sigma * zE * hy[:, None]
        den = self.element_currents()
        if mask is not None:
            num, den = num[mask], den[mask]
        return complex(num.sum() / den.sum())

    def current_density(self) -> np.ndarray:
        """J = sigma E at element centres (A/m^2), shape of ``sigma``."""
        Em = 0.25 * (self.E[:-1, :-1] + self.E[1:, :-1] + self.E[:-1, 1:] + self.E[1:, 1:])
        return self.sigma * Em


@contextmanager
def _few_blas_threads(n: int = 4):
    """Cap OpenBLAS threads while SuperLU runs. SuperLU gains nothing from
    them here, and on a loaded machine oversubscribed BLAS threads slowed a
    130k-unknown solve from 0.4 s to minutes. Does nothing if OpenBLAS is not
    the loaded BLAS."""
    lib = None
    for name in ("libopenblas.so.0", "libopenblas.so", "libopenblas.dylib"):
        try:
            lib = ctypes.CDLL(name)
            old = lib.openblas_get_num_threads()
            break
        except (OSError, AttributeError):
            lib = None
    if lib is None:
        yield
        return
    lib.openblas_set_num_threads(min(n, old))
    try:
        yield
    finally:
        lib.openblas_set_num_threads(old)


def assemble(y: np.ndarray, z: np.ndarray, sigma: np.ndarray, omega: float, k2: float = 0.0) -> sp.csr_matrix:
    """Global Q1 matrix of  int grad v . grad E + int (k2 + i w mu0 sigma) v E  (all nodes).

    ``k2`` is the squared wavenumber along the invariant direction: 0 for a
    2-D problem, k_y^2 for one Fourier component of a 2.5-D problem (fem25d)."""
    ny, nz = y.size, z.size
    hy, hz = np.diff(y), np.diff(z)
    HY, HZ = np.meshgrid(hy, hz, indexing="ij")
    c1 = (HZ / HY).ravel()
    c2 = (HY / HZ).ravel()
    c3 = ((k2 + 1j * omega * MU0 * sigma) * HY * HZ).ravel()
    local = c1[:, None, None] * _KM + c2[:, None, None] * _MK + c3[:, None, None] * _MM  # (ne, 4, 4)
    IY, IZ = np.meshgrid(np.arange(ny - 1), np.arange(nz - 1), indexing="ij")
    base = (IY * nz + IZ).ravel()
    conn = np.column_stack([base, base + 1, base + nz, base + nz + 1])  # (a,b) = (0,0),(0,1),(1,0),(1,1)
    rows = np.repeat(conn, 4, axis=1).ravel()
    cols = np.tile(conn, (1, 4)).ravel()
    return sp.coo_matrix((local.ravel(), (rows, cols)), shape=(ny * nz, ny * nz)).tocsr()


def solve_line_current(model, T: float, src: LineSource | None = None, spec: MeshSpec | None = None,
                       mesh: tuple[np.ndarray, np.ndarray] | None = None) -> FEM2DSolution:
    """Build the mesh (or use ``mesh``), assemble, impose E = 0 on the box and solve."""
    src = src or LineSource()
    omega = 2.0 * np.pi / T
    y, z = build_mesh(model, T, src, spec) if mesh is None else mesh
    iy_s = np.flatnonzero(np.isclose(y, src.y0, rtol=0, atol=1e-6))
    iz_s = np.flatnonzero(np.isclose(z, -src.h, rtol=0, atol=1e-6))
    if iy_s.size != 1 or iz_s.size != 1 or not np.any(z == 0.0):
        raise ValueError("mesh must have nodes at the source and a line at z = 0")
    yc, zc = 0.5 * (y[1:] + y[:-1]), 0.5 * (z[1:] + z[:-1])
    Yc, Zc = np.meshgrid(yc, zc, indexing="ij")
    sigma = np.where(Zc > 0, model.sigma(Yc, Zc), 0.0)
    A = assemble(y, z, sigma, omega)
    ny, nz = y.size, z.size
    interior = np.zeros((ny, nz), dtype=bool)
    interior[1:-1, 1:-1] = True
    idx = np.flatnonzero(interior.ravel())
    A_ii = A[idx][:, idx].tocsc()
    b = np.zeros(ny * nz, dtype=complex)
    b[iy_s[0] * nz + iz_s[0]] = -1j * omega * MU0 * src.I
    E = np.zeros(ny * nz, dtype=complex)
    with _few_blas_threads():
        # the matrix is structurally symmetric: minimum degree on A^T + A beats COLAMD by ~2x
        E[idx] = spla.spsolve(A_ii, b[idx], permc_spec="MMD_AT_PLUS_A")
    return FEM2DSolution(model, float(T), src, y, z, sigma, E.reshape(ny, nz), n_unknowns=idx.size)
