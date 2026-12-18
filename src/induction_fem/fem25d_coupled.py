"""Coupled 2.5-D finite elements: a finite electrojet over a straight coast.

The scalar 2.5-D form (``fem25d``) needs a layered earth. Over a coast
parallel to the electrojet the conductivity is sigma(x, z): current that
crosses the coast leaves charge on it, and the TE and TM modes couple. Axes and
source are fem25d's: x north, y east (along the electrojet and the coast), z
down; the U-current ``I0`` from (0, -L/2) to (0, L/2) at height ``h``, replaced
by its divergence-free equivalent sheet J_s = (d_y psi, -d_x psi, 0) delta(z + h)
(Fukushima: the field-aligned currents induce nothing).

After a Fourier transform along y (d_y -> i k_y) every field follows from the
two components along strike, E_y and H_y (the standard coupled 2.5-D form of
controlled-source EM: Stoyer & Greenfield 1976, Unsworth et al. 1993, Mitsuhata
2000, Key & Ovall 2011). With
z^ = i w mu0 and gamma^2 = k_y^2 + z^ sigma, in a source-free region

    E_x = -(z^ d_z H_y + i k_y d_x E_y) / gamma^2,
    E_z =  (z^ d_x H_y - i k_y d_z E_y) / gamma^2,

and Ampere (y) and Faraday (y) become

    div(sigma/gamma^2 grad E_y) - sigma E_y
        + i k_y [d_x(gamma^-2 d_z H_y) - d_z(gamma^-2 d_x H_y)] = J_y - i k_y div(J_s / gamma^2),
    div(z^/gamma^2 grad H_y) - z^ H_y
        + i k_y [d_z(gamma^-2 d_x E_y) - d_x(gamma^-2 d_z E_y)] = d_x(z^ J_z / gamma^2) - d_z(z^ J_x / gamma^2).

The coupling terms vanish inside any uniform region and act only where gamma
jumps: at the surface, at every layer interface and at the coast.

Weak form, with Q1 elements v, w on fem2d's tensor mesh and sigma constant in
each element:

    int sigma/gamma^2 grad v.grad E_y + sigma v E_y + i k_y/gamma^2 (d_x v d_z H_y - d_z v d_x H_y) = 0,
    int z^/gamma^2 grad w.grad H_y + z^ w H_y + i k_y/gamma^2 (d_z w d_x E_y - d_x w d_z E_y)
        = -(z^ / k_y) int psi^(x) i d_z w(x, -h) dx.

The matrix [[A_E, C], [C^T, A_H]] is complex symmetric. On a rectangle the
coupling integral int (d_x phi_i d_z phi_j - d_z phi_i d_x phi_j) does not depend
on the element's size.

**Air.** sigma = 0 exactly. There H = -grad(Phi) (H_y = -i k_y Phi) does not
depend on E_y, and E_y drops out of every equation except through its surface
values. So E_y unknowns live only on earth nodes (z >= 0) and H_y everywhere:
the exact sigma_air -> 0 limit, with no small air conductivity to choose.

**Source.** The sheet makes H_y jump by -i k_y psi^ across z = -h, which a
continuous Q1 field cannot do. d_z w on the source row is therefore the mean of
its two one-sided values: the sheet is smeared over the two adjacent element
rows, centred on z = -h, which changes the field in the earth by O((k dz)^2).

**Solver.** The blocks span about ten orders of magnitude. Scaled
symmetrically to a unit diagonal, the system factors with SuperLU on a minimum
degree ordering of A^T + A, preferring diagonal pivots (unscaled, partial
pivoting chose off-diagonal pivots and five times the fill). If the residual
is poor it refactors with full partial pivoting.

At k_y = 0 the source excites only E_y (2-D Fukushima: no TM), which is fem2d's
E-polarization by an infinite line current I0 L; that term uses fem2d.

**Outputs.** The depth-integrated current K = int J dz for each element
column, over the whole earth and over named regions (default: the ocean of a
``CoastModel``). In each element E_x and E_z are affine, so the element mean is
the centre value and the integrals are exact for the discrete field. The map
along the electrojet is fem25d's Fourier series: K_east is even in y and
K_north odd.

The electric field at the top of the solid earth (the sea floor under water,
the ground surface on land), which drives submarine cables: E_y there is
nodal. E_x is continuous across the sea floor but follows from d_z H_y, which
an element gives to second order only at its centre; it is extrapolated to the
sea floor from the two element rows below (the water above is usually too
thin to hold two rows per skin depth). ``sections`` keeps the whole field E (3, nx-1, nz-1) at chosen
distances along the electrojet, for vertical sections.

``te_only=True`` instead solves fem25d's scalar equation with sigma(x, z): the
purely inductive approximation that ignores the charge at the coast. It does
not conserve current across the coast and is only for comparison.

The coast model is fem2d's ``CoastModel``; its across coordinate (``coast_y``)
is north here, so the ocean lies at x < ``coast_y``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .fem2d import _KM, _MK, _MM, FEM2DSolution, MeshSpec, _few_blas_threads, assemble, build_mesh, solve_line_current
from .fem25d import DEFAULT_PERIOD, _source_load, psi_moments
from .reference import MU0, LineSource

_G = np.array([[-0.5, -0.5], [0.5, 0.5]])  # G[a, c] = int X_a' X_c dx on one element
COUPLING = np.kron(_G, _G.T) - np.kron(_G.T, _G)  # int (d_x phi_i d_z phi_j - d_z phi_i d_x phi_j)


# ----------------------------------------------------------------- assembly
@dataclass
class CoupledAssembler:
    """Fixed sparsity of the reduced coupled system on one mesh; only the
    coefficients change with k_y. Unknowns: E_y on interior earth nodes
    (z >= 0), then H_y on all interior nodes."""

    x: np.ndarray
    z: np.ndarray
    sigma: np.ndarray  # (nx-1, nz-1); 0 in the air
    omega: float

    def __post_init__(self) -> None:
        nx, nz = self.x.size, self.z.size
        self.N = N = nx * nz
        hx, hz = np.diff(self.x), np.diff(self.z)
        HX, HZ = np.meshgrid(hx, hz, indexing="ij")
        self._stiff = (HZ / HX).ravel()[:, None, None] * _KM + (HX / HZ).ravel()[:, None, None] * _MK
        self._mass = (HX * HZ).ravel()[:, None, None] * _MM
        IX, IZ = np.meshgrid(np.arange(nx - 1), np.arange(nz - 1), indexing="ij")
        base = (IX * nz + IZ).ravel()
        conn = np.column_stack([base, base + 1, base + nz, base + nz + 1])
        r, c = np.repeat(conn, 4, axis=1).ravel(), np.tile(conn, (1, 4)).ravel()
        rows = np.concatenate([r, r + N, r, r + N])  # blocks: EE, HH, EH, HE
        cols = np.concatenate([c, c + N, c + N, c])
        interior = np.zeros((nx, nz), dtype=bool)
        interior[1:-1, 1:-1] = True
        earth = interior & (self.z[None, :] >= 0.0)
        self.dof_E = np.flatnonzero(earth.ravel())
        self.dof_H = np.flatnonzero(interior.ravel())
        new = np.full(2 * N, -1)
        new[self.dof_E] = np.arange(self.dof_E.size)
        new[N + self.dof_H] = self.dof_E.size + np.arange(self.dof_H.size)
        self.n = self.dof_E.size + self.dof_H.size
        rr, cc = new[rows], new[cols]
        self._keep = (rr >= 0) & (cc >= 0)
        key = cc[self._keep].astype(np.int64) * self.n + rr[self._keep]  # column-major = CSC order
        uniq, self._slot = np.unique(key, return_inverse=True)
        self._indices = (uniq % self.n).astype(np.int32)
        self._indptr = np.searchsorted(uniq // self.n, np.arange(self.n + 1)).astype(np.int32)

    def matrix(self, ky: float) -> sp.csc_matrix:
        zh = 1j * self.omega * MU0
        s = self.sigma.ravel()
        g2 = ky * ky + zh * s
        a, b, c = s / g2, zh / g2, 1j * ky / g2
        AE = a[:, None, None] * self._stiff + s[:, None, None] * self._mass
        AH = b[:, None, None] * self._stiff + zh * self._mass
        C = c[:, None, None] * COUPLING
        data = np.concatenate([AE.ravel(), AH.ravel(), C.ravel(), np.transpose(C, (0, 2, 1)).ravel()])[self._keep]
        vals = np.bincount(self._slot, weights=data.real) + 1j * np.bincount(self._slot, weights=data.imag)
        return sp.csc_matrix((vals, self._indices, self._indptr), shape=(self.n, self.n))

    def load(self, iz_s: int, ky: float, I0: complex, L: float) -> np.ndarray:
        """f_H(w) = -(z^ / k_y) int psi^ i <d_z w>(x, -h) dx on the reduced unknowns."""
        x, z, nz = self.x, self.z, self.z.size
        dza, dzb = z[iz_s] - z[iz_s - 1], z[iz_s + 1] - z[iz_s]
        pre = -1j * (1j * self.omega * MU0) / ky * 0.5 * psi_moments(x, ky, I0, L)
        f = np.zeros(self.N, dtype=complex)
        for j, wgt in ((iz_s - 1, -1.0 / dza), (iz_s, 1.0 / dza - 1.0 / dzb), (iz_s + 1, 1.0 / dzb)):
            f[np.arange(x.size) * nz + j] += pre * wgt
        return np.concatenate([np.zeros(self.dof_E.size, dtype=complex), f[self.dof_H]])

    def unpack(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Ey, Hy = np.zeros(self.N, dtype=complex), np.zeros(self.N, dtype=complex)
        Ey[self.dof_E], Hy[self.dof_H] = u[: self.dof_E.size], u[self.dof_E.size :]
        shape = (self.x.size, self.z.size)
        return Ey.reshape(shape), Hy.reshape(shape)


def solve_scaled(A: sp.csc_matrix, f: np.ndarray, pivot: float = 0.1) -> tuple[np.ndarray, float]:
    """Solve A u = f after scaling A to a unit diagonal; returns u and the
    relative residual of the scaled system."""
    d = 1.0 / np.sqrt(np.abs(A.diagonal()))
    D = sp.diags(d)
    As = (D @ A @ D).tocsc()
    rhs = d * f
    with _few_blas_threads():
        lu = spla.splu(As, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=pivot, options={"SymmetricMode": True})
        y = lu.solve(rhs)
        res = float(np.linalg.norm(As @ y - rhs) / np.linalg.norm(rhs))
        if res > 1e-10:
            y = spla.splu(As).solve(rhs)
            res = float(np.linalg.norm(As @ y - rhs) / np.linalg.norm(rhs))
    return d * y, res


def element_fields(x: np.ndarray, z: np.ndarray, sigma: np.ndarray, omega: float, ky: float, Ey: np.ndarray,
                   Hy: np.ndarray) -> np.ndarray:
    """E = (E_north, E_east, E_down) at element centres, shape (3, nx-1, nz-1);
    0 in the air. E_x and E_z are affine in each element, so these are also the
    element means."""
    hx, hz = np.diff(x)[:, None], np.diff(z)[None, :]

    def ddx(u):
        return (u[1:, :-1] + u[1:, 1:] - u[:-1, :-1] - u[:-1, 1:]) / (2.0 * hx)

    def ddz(u):
        return (u[:-1, 1:] + u[1:, 1:] - u[:-1, :-1] - u[1:, :-1]) / (2.0 * hz)

    zh = 1j * omega * MU0
    earth = sigma > 0
    g2 = np.where(earth, ky * ky + zh * sigma, 1.0)
    E = np.zeros((3, *sigma.shape), dtype=complex)
    E[0] = -(zh * ddz(Hy) + 1j * ky * ddx(Ey)) / g2
    E[1] = 0.25 * (Ey[:-1, :-1] + Ey[1:, :-1] + Ey[:-1, 1:] + Ey[1:, 1:])
    E[2] = (zh * ddx(Hy) - 1j * ky * ddz(Ey)) / g2
    return np.where(earth[None], E, 0.0)


def seafloor_rows(earth: np.ndarray, wet: np.ndarray) -> np.ndarray:
    """Top element row of the solid earth in each column: its top edge is the
    sea floor or the ground surface. ``earth`` and ``wet`` are element masks,
    shape (nx-1, nz-1)."""
    solid = earth & ~wet
    if not solid.any(axis=1).all():
        raise ValueError("every column needs solid earth below the water")
    return np.argmax(solid, axis=1)


def seafloor_fields(x: np.ndarray, z: np.ndarray, sigma: np.ndarray, omega: float, ky: float, Ey: np.ndarray,
                    Hy: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Horizontal E (2, nx-1) [north, east] at the midpoints of the sea-floor
    edges (``seafloor_rows``). E_east is nodal. E_north needs d_z H_y at the
    edge: the element difference quotients are second-order values at the
    centres of the two rows below, extrapolated linearly to the edge (one row
    only where the second lies in another material)."""
    i, j = np.arange(x.size - 1), rows
    zh = 1j * omega * MU0
    d = np.diff(z)

    def dHdz(jj):
        return 0.5 * (Hy[i, jj + 1] - Hy[i, jj] + Hy[i + 1, jj + 1] - Hy[i + 1, jj]) / d[jj]

    g1, g2 = dHdz(j), dHdz(j + 1)
    same = sigma[i, j + 1] == sigma[i, j]
    g = np.where(same, g1 + (g1 - g2) * d[j] / (d[j] + d[j + 1]), g1)
    dEdx = (Ey[i + 1, j] - Ey[i, j]) / np.diff(x)
    En = -(zh * g + 1j * ky * dEdx) / (ky * ky + zh * sigma[i, j])
    return np.stack([En, 0.5 * (Ey[i, j] + Ey[i + 1, j])])


def line_seafloor(line: FEM2DSolution, water=None) -> tuple[np.ndarray, np.ndarray]:
    """E along the line (V/m) at the top of the solid earth for fem2d's
    infinite line current, at the element-column centres: (x_c, E). ``water``
    is ``fn(x, z) -> bool``; by default the ocean of a ``CoastModel``."""
    x, z = line.y, line.z
    xc, zc = 0.5 * (x[1:] + x[:-1]), 0.5 * (z[1:] + z[:-1])
    Xc, Zc = np.meshgrid(xc, zc, indexing="ij")
    water = water or getattr(line.model, "ocean_mask", None)
    wet = (np.asarray(water(Xc, Zc), dtype=bool) if water else np.zeros(Xc.shape, dtype=bool)) & (Zc > 0)
    rows = seafloor_rows(Zc > 0, wet)
    i = np.arange(xc.size)
    return xc, 0.5 * (line.E[i, rows] + line.E[i + 1, rows])


def solve_wavenumber(x: np.ndarray, z: np.ndarray, sigma: np.ndarray, omega: float, ky: float, I0: complex,
                     L: float, h: float, assembler: CoupledAssembler | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Nodal E_y and H_y, shape (nx, nz), for one k_y > 0, and the solver residual."""
    if ky <= 0.0:
        raise ValueError("k_y must be positive (k_y = 0 is fem2d's E-polarization)")
    asm = assembler or CoupledAssembler(x, z, sigma, omega)
    iz_s = int(np.flatnonzero(np.isclose(z, -h, rtol=0, atol=1e-6))[0])
    u, res = solve_scaled(asm.matrix(ky), asm.load(iz_s, ky, I0, L))
    Ey, Hy = asm.unpack(u)
    return Ey, Hy, res


# ------------------------------------------------------------------ solution
@dataclass
class Coupled25DSolution:
    """Depth-integrated earth current of the finite electrojet, per wavenumber.

    ``K_hat[region]`` has shape (n_k, 2, nx-1): for k_y = ``ks[m]`` and element
    column i, int sigma E^ dz over the region (component 0 north, 1 east).
    Region ``"all"`` is the whole earth."""

    model: object
    T: float
    I0: complex
    L: float
    h: float
    period: float
    x: np.ndarray
    z: np.ndarray
    sigma: np.ndarray
    ks: np.ndarray
    K_hat: dict[str, np.ndarray]
    te_only: bool = False
    n_unknowns: int = 0
    info: dict = field(default_factory=dict)
    seafloor_hat: np.ndarray | None = None  # (n_k, 2, nx-1): E^ at the top of the solid earth [north, east]
    seafloor_depth: np.ndarray | None = None  # (nx-1,) its depth in each column
    E_sections: dict = field(default_factory=dict)  # east position -> E (3, nx-1, nz-1) [north, east, down]
    E_depths: dict = field(default_factory=dict)  # depth -> (element row, E^ (n_k, 3, nx-1) [north, east, down])

    @property
    def xc(self) -> np.ndarray:
        return 0.5 * (self.x[1:] + self.x[:-1])

    def _series(self, hat: np.ndarray, east: np.ndarray, even: bool) -> np.ndarray:
        """Fourier series along the electrojet: hat (n_k, n) -> (n_east, n)."""
        east = np.atleast_1d(np.asarray(east, dtype=float))
        k = self.ks[1:]
        if even:
            return (hat[0][None, :] + 2.0 * np.cos(np.outer(east, k)) @ hat[1:]) / self.period
        return 2j * (np.sin(np.outer(east, k)) @ hat[1:]) / self.period

    def _at(self, hat: np.ndarray, north: np.ndarray) -> np.ndarray:
        """Interpolate (n_k, nx-1) column values to ``north``."""
        north = np.atleast_1d(np.asarray(north, dtype=float))
        return np.array([np.interp(north, self.xc, r.real) + 1j * np.interp(north, self.xc, r.imag) for r in hat])

    def sheet_current(self, north: np.ndarray, east: np.ndarray, region: str = "all") -> np.ndarray:
        """K = int J dz (A/m) on the map grid, shape (2, n_north, n_east) [north, east]."""
        Kh = self.K_hat[region]
        Kn = self._series(self._at(Kh[:, 0], north), east, even=False)
        Ke = self._series(self._at(Kh[:, 1], north), east, even=True)
        return np.stack([Kn.T, Ke.T])

    def stream_function(self, north: np.ndarray, east: np.ndarray, region: str = "all") -> np.ndarray:
        """psi (A) of the depth-integrated current K of ``region``, with
        K = (d psi / d east, -d psi / d north) [north, east] as in
        electrojet_cim: shape (n_north, n_east), complex (Re psi for Re K).
        Contours at equal steps carry equal current between them.

        For k_y > 0, psi^ = K^_north / (i k_y): exact wherever div K = 0, and
        continuous across a coast, where only the along-shore current jumps.
        The k_y = 0 term (the current averaged along the period, O(L/period))
        is -int K^_east dx / period, its constant chosen so that psi is odd in
        x for a layered earth (half the step on each side)."""
        north = np.atleast_1d(np.asarray(north, dtype=float))
        east = np.atleast_1d(np.asarray(east, dtype=float))
        Kh = self.K_hat[region]
        k = self.ks[1:]
        Kn = self._at(Kh[1:, 0], north)  # (n_k - 1, n_north)
        psi = -2j * (np.cos(np.outer(east, k)) @ (Kn / k[:, None])) / self.period
        cum = np.concatenate([[0.0], np.cumsum(Kh[0, 1] * np.diff(self.x))])  # at the mesh nodes
        cum_n = np.interp(north, self.x, cum.real) + 1j * np.interp(north, self.x, cum.imag)
        psi0 = (0.5 * cum[-1] - cum_n) / self.period
        return (psi + psi0[None, :]).T

    def midplane_current(self, region: str = "all") -> tuple[np.ndarray, np.ndarray]:
        """K_east(x, y = 0) (A/m) at the element-column centres: the current
        crossing the plane through the middle of the electrojet."""
        return self.xc, self._series(self.K_hat[region][:, 1], np.zeros(1), even=True)[0]

    def current_within(self, X: np.ndarray, about: float = 0.0, region: str = "all") -> np.ndarray:
        """Earth current (A) crossing y = 0 within |x - about| < X, divided by I0.
        A return current is negative."""
        _, Ke = self.midplane_current(region)
        cum = np.concatenate([[0.0], np.cumsum(Ke * np.diff(self.x))])
        X = np.atleast_1d(np.asarray(X, dtype=float))

        def at(s):
            return np.interp(s, self.x, cum.real) + 1j * np.interp(s, self.x, cum.imag)

        return (at(about + X) - at(about - X)) / self.I0

    def seafloor_field(self, north: np.ndarray, east: np.ndarray) -> np.ndarray:
        """Horizontal E (V/m) at the top of the solid earth (sea floor or
        ground surface) on the map grid, shape (2, n_north, n_east) [north, east]."""
        S = self.seafloor_hat
        En = self._series(self._at(S[:, 0], north), east, even=False)
        Ee = self._series(self._at(S[:, 1], north), east, even=True)
        return np.stack([En.T, Ee.T])

    def section(self, east: float) -> np.ndarray:
        """E (V/m) in the vertical plane y = ``east``, element centres, shape
        (3, nx-1, nz-1) [north, east, down]; 0 in the air. J = sigma E."""
        for y, E in self.E_sections.items():
            if np.isclose(y, east, rtol=0, atol=1e-6):
                return E
        raise KeyError(f"no section at east = {east} m; pass sections=[...] to u_current_coupled")

    def depth_slice(self, depth: float, north: np.ndarray, east: np.ndarray, current: bool = False) -> np.ndarray:
        """E (V/m), or J = sigma E (A/m^2) with ``current``, on the map grid at
        the centres of the element row that holds ``depth`` (see
        :meth:`slice_depth`): shape (3, n_north, n_east) [north, east, down]."""
        for d, (row, hat) in self.E_depths.items():
            if np.isclose(d, depth, rtol=0, atol=1e-6):
                if current:
                    hat = hat * self.sigma[:, row][None, None, :]
                En = self._series(self._at(hat[:, 0], north), east, even=False)
                Ee = self._series(self._at(hat[:, 1], north), east, even=True)
                Ed = self._series(self._at(hat[:, 2], north), east, even=False)
                return np.stack([En.T, Ee.T, Ed.T])
        raise KeyError(f"no slice at depth = {depth} m; pass depths=[...] to u_current_coupled")

    def slice_depth(self, depth: float) -> float:
        """The depth (m) at which :meth:`depth_slice` actually samples: the
        centre of the element row holding ``depth``."""
        for d, (row, _) in self.E_depths.items():
            if np.isclose(d, depth, rtol=0, atol=1e-6):
                return float(0.5 * (self.z[row] + self.z[row + 1]))
        raise KeyError(f"no slice at depth = {depth} m; pass depths=[...] to u_current_coupled")

    def coast_current(self, east: np.ndarray) -> np.ndarray:
        """K_north (A/m) crossing the coast, as a function of ``east``: positive
        from the ocean onto land. Zero for an infinite electrojet."""
        lines = getattr(self.model, "y_lines", [])
        if not lines:
            raise ValueError("the model has no coast")
        return self._series(self._at(self.K_hat["all"][:, 0], [lines[0]]), east, even=False)[:, 0]


def u_current_coupled(
    model,
    T: float,
    I0: complex,
    L: float,
    h: float,
    spec: MeshSpec | None = None,
    k_max: float | None = None,
    period: float = DEFAULT_PERIOD,
    regions: dict | None = None,
    te_only: bool = False,
    water=None,
    sections=(),
    depths=(),
) -> Coupled25DSolution:
    """The U-current over ``model`` (``LayeredModel``, ``CoastModel`` or ``ShelfModel``), one
    coupled solve per k_y = 2 pi m / period up to ``k_max`` (default 7 / h).

    ``regions`` maps names to ``fn(x, z) -> bool`` at element centres; by
    default the ocean of a ``CoastModel``. ``water`` (same form; default the
    ocean) lies on the solid earth whose top carries the sea-floor field.
    ``sections`` lists distances along the electrojet (m) at which to keep E;
    ``depths`` lists depths (m) at which to keep E per wavenumber, for maps
    (the element row holding each depth: an interface belongs to the row below)."""
    spec = spec or MeshSpec(R=1e8)
    k_max = 7.0 / h if k_max is None else k_max
    omega = 2.0 * np.pi / T
    if regions is None:
        regions = {"ocean": model.ocean_mask} if hasattr(model, "ocean_mask") else {}
    x, z = build_mesh(model, T, LineSource(h=h, I=abs(I0)), spec)
    xc, zc = 0.5 * (x[1:] + x[:-1]), 0.5 * (z[1:] + z[:-1])
    Xc, Zc = np.meshgrid(xc, zc, indexing="ij")
    sigma = np.where(Zc > 0, model.sigma(Xc, Zc), 0.0)
    hz = np.diff(z)[None, :]
    masks = {"all": sigma > 0, **{k: np.asarray(fn(Xc, Zc), dtype=bool) & (sigma > 0) for k, fn in regions.items()}}
    ks = 2.0 * np.pi / period * np.arange(0, int(np.ceil(k_max * period / (2.0 * np.pi))) + 1)
    K_hat = {k: np.zeros((ks.size, 2, xc.size), dtype=complex) for k in masks}
    water = water or getattr(model, "ocean_mask", None)
    wet = (np.asarray(water(Xc, Zc), dtype=bool) if water else np.zeros(sigma.shape, dtype=bool)) & (sigma > 0)
    rows = seafloor_rows(sigma > 0, wet)
    S_hat = np.zeros((ks.size, 2, xc.size), dtype=complex)
    sections = [float(y) for y in sections]
    E_sec = {y: np.zeros((3, *sigma.shape), dtype=complex) for y in sections}
    E_dep = {}
    for d in (float(d) for d in depths):
        if not 0.0 <= d < z[-1]:
            raise ValueError(f"depth {d} m is not in the earth")
        row = int(np.searchsorted(z, d, side="right") - 1)
        E_dep[d] = (row, np.zeros((ks.size, 3, xc.size), dtype=complex))

    def reduce(m: int, E: np.ndarray, S: np.ndarray) -> None:
        for name, mask in masks.items():
            J = np.where(mask[None], sigma[None] * E[:2], 0.0)
            K_hat[name][m] = (J * hz[None]).sum(axis=2)
        S_hat[m] = S
        for row, hat in E_dep.values():
            hat[m] = E[:, :, row]
        for y, acc in E_sec.items():  # Fourier series: E_east even in y, E_north and E_down odd
            even = (1.0 if m == 0 else 2.0 * np.cos(ks[m] * y)) / period
            odd = 0.0 if m == 0 else 2j * np.sin(ks[m] * y) / period
            acc[1] += even * E[1]
            acc[[0, 2]] += odd * E[[0, 2]]

    t0 = time.perf_counter()
    line = solve_line_current(model, T, LineSource(h=h, I=I0 * L), mesh=(x, z))  # k_y = 0
    E0 = np.zeros((3, *sigma.shape), dtype=complex)
    E0[1] = 0.25 * (line.E[:-1, :-1] + line.E[1:, :-1] + line.E[:-1, 1:] + line.E[1:, 1:])
    i_col = np.arange(xc.size)
    reduce(0, E0, np.stack([np.zeros(xc.size, dtype=complex), 0.5 * (line.E[i_col, rows] + line.E[i_col + 1, rows])]))
    iz_s = int(np.flatnonzero(np.isclose(z, -h, rtol=0, atol=1e-6))[0])
    residuals = []
    if te_only:
        nx, nz = x.size, z.size
        interior = np.zeros((nx, nz), dtype=bool)
        interior[1:-1, 1:-1] = True
        idx = np.flatnonzero(interior.ravel())
        hx = np.diff(x)[:, None]
        n_unknowns = idx.size
        for m, ky in enumerate(ks[1:], start=1):
            A = assemble(x, z, sigma, omega, k2=ky * ky)[idx][:, idx].tocsc()
            F = np.zeros(nx * nz, dtype=complex)
            with _few_blas_threads():
                F[idx] = spla.spsolve(A, _source_load(x, nz, iz_s, ky, I0, L, omega)[idx], permc_spec="MMD_AT_PLUS_A")
            F = F.reshape(nx, nz)
            E = np.zeros((3, *sigma.shape), dtype=complex)
            E[0] = 1j * ky * 0.25 * (F[:-1, :-1] + F[1:, :-1] + F[:-1, 1:] + F[1:, 1:])
            E[1] = -(F[1:, :-1] + F[1:, 1:] - F[:-1, :-1] - F[:-1, 1:]) / (2.0 * hx)
            Fs = F[i_col, rows], F[i_col + 1, rows]
            reduce(m, E, np.stack([0.5j * ky * (Fs[0] + Fs[1]), -(Fs[1] - Fs[0]) / hx[:, 0]]))
    else:
        asm = CoupledAssembler(x, z, sigma, omega)
        n_unknowns = asm.n
        for m, ky in enumerate(ks[1:], start=1):
            Ey, Hy, res = solve_wavenumber(x, z, sigma, omega, ky, I0, L, h, assembler=asm)
            residuals.append(res)
            reduce(m, element_fields(x, z, sigma, omega, ky, Ey, Hy),
                   seafloor_fields(x, z, sigma, omega, ky, Ey, Hy, rows))
    info = {"seconds": time.perf_counter() - t0, "k_max": ks[-1],
            "max_residual": max(residuals) if residuals else 0.0}
    return Coupled25DSolution(model, float(T), I0, float(L), float(h), float(period), x, z, sigma, ks, K_hat,
                              te_only=te_only, n_unknowns=n_unknowns, info=info, seafloor_hat=S_hat,
                              seafloor_depth=z[rows], E_sections=E_sec, E_depths=E_dep)
