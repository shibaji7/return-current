"""1-D finite elements for the TE mode in a layered earth.

Solves, for a horizontal wavenumber ``k >= 0`` (``k = 0`` is the plane wave),

    -E'' + (k^2 + i w mu0 sigma(z)) E = 0      on 0 <= z <= z_max

with

* a Neumann condition at the surface carrying the surface field H0
  (H_y = -E'/(i w mu0), so E'(0) = -i w mu0 H0), and
* an exact Robin condition at z_max from the half-space below,
  E'(z_max) = -Gamma_N E(z_max), Gamma_N = sqrt(k^2 + i w mu0 sigma_N).

Weak form: find E in P_p such that for all test functions v

    int v' E' dz + int (k^2 + i w mu0 sigma) v E dz + Gamma_N v(z_max) E(z_max) = i w mu0 H0 v(0).

Lagrange elements of degree 1 or 2 are used on a mesh with a node at every
layer interface, so sigma is constant in each element and the element
matrices are exact. Because no Dirichlet condition is imposed, v = 1 is a
valid test function: at k = 0 the discrete solution satisfies Ampere's law
(total current = H0) to round-off. That check is therefore a consistency
check, not a convergence check; the running integral of J at intermediate
depths is where discretisation error shows.

Conventions follow :mod:`return_current`: exp(+i w t), z positive down.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .reference import MU0, LayeredEarth

# Exact element matrices on [0, h] for unit coefficient (local order: left, [mid,] right).
_K1 = np.array([[1.0, -1.0], [-1.0, 1.0]])
_M1 = np.array([[2.0, 1.0], [1.0, 2.0]]) / 6.0
_K2 = np.array([[7.0, -8.0, 1.0], [-8.0, 16.0, -8.0], [1.0, -8.0, 7.0]]) / 3.0
_M2 = np.array([[4.0, 2.0, -1.0], [2.0, 16.0, 2.0], [-1.0, 2.0, 4.0]]) / 30.0
_GX, _GW = np.polynomial.legendre.leggauss(6)  # exact for the integrands used below


def decay_length(k: float, omega: float, sigma: float) -> float:
    """1 / Re(Gamma): the e-folding depth of the TE field in a layer."""
    return float(1.0 / np.real(np.sqrt(k * k + 1j * omega * MU0 * sigma)))


def layered_mesh(
    earth: LayeredEarth,
    T: float,
    k: float = 0.0,
    zmax: float | None = None,
    elems_per_decay: float = 10.0,
    growth: float = 1.1,
    min_elems_per_layer: int = 2,
) -> np.ndarray:
    """Element vertices (m) from 0 to ``zmax`` with a vertex on every interface.

    Finite layers get uniform elements of size <= decay_length / elems_per_decay
    (decay_length = 1/Re Gamma_j). Below the last interface the elements grow
    geometrically by ``growth`` from the same size. The default zmax is the
    last interface plus two decay lengths of the half-space; the Robin
    condition is exact for any zmax >= last interface.
    """
    omega = 2.0 * np.pi / T
    sig = earth.sigma
    tops = np.concatenate([[0.0], earth.interfaces])
    l_half = decay_length(k, omega, sig[-1])
    zmax = tops[-1] + 2.0 * l_half if zmax is None else float(zmax)
    if zmax < tops[-1]:
        raise ValueError("zmax must lie in the bottom half-space (>= last interface)")
    pieces = [np.array([0.0])]
    for j in range(earth.n_layers - 1):
        d = earth.thickness[j]
        h = decay_length(k, omega, sig[j]) / elems_per_decay
        n = max(min_elems_per_layer, int(np.ceil(d / h)))
        pieces.append(np.linspace(tops[j], tops[j + 1], n + 1)[1:])
    if zmax > tops[-1]:
        h0 = l_half / elems_per_decay
        z, edges = tops[-1], []
        while z < zmax:
            z = min(z + h0, zmax)
            if zmax - z < 0.3 * h0:  # avoid a sliver element at the bottom
                z = zmax
            edges.append(z)
            h0 *= growth
        pieces.append(np.array(edges))
    return np.concatenate(pieces)


def refine(vertices: np.ndarray, times: int = 1) -> np.ndarray:
    """Bisect every element ``times`` times (nested meshes for convergence studies)."""
    v = np.asarray(vertices, dtype=float)
    for _ in range(times):
        mid = 0.5 * (v[1:] + v[:-1])
        out = np.empty(v.size + mid.size)
        out[0::2], out[1::2] = v, mid
        v = out
    return v


@dataclass
class FEM1DSolution:
    """Discrete TE solution. ``dofs`` are the node coordinates (vertices, plus
    element midpoints for P2) in increasing depth, ``E`` the nodal values."""

    earth: LayeredEarth
    T: float
    k: float
    H0: complex
    degree: int
    vertices: np.ndarray
    elem_sigma: np.ndarray
    dofs: np.ndarray
    E: np.ndarray
    gamma_bottom: complex

    @property
    def omega(self) -> float:
        return 2.0 * np.pi / self.T

    @property
    def zmax(self) -> float:
        return float(self.vertices[-1])

    @property
    def C(self) -> complex:
        """C-response -E(0)/E'(0) = E(0) / (i w mu0 H0) (m)."""
        return complex(self.E[0] / (1j * self.omega * MU0 * self.H0))

    @property
    def p(self) -> complex:
        """Image depth (meaningful at k = 0, where it equals Z / (i w mu0))."""
        return self.C

    # ------------------------------------------------------------ evaluation
    def _element_dofs(self) -> np.ndarray:
        ne = self.vertices.size - 1
        if self.degree == 1:
            return np.column_stack([np.arange(ne), np.arange(1, ne + 1)])
        return np.column_stack([2 * np.arange(ne), 2 * np.arange(ne) + 1, 2 * np.arange(ne) + 2])

    def _basis(self, xi: np.ndarray) -> np.ndarray:
        """Shape functions at reference points xi in [0, 1], shape (len(xi), p+1)."""
        if self.degree == 1:
            return np.column_stack([1 - xi, xi])
        return np.column_stack([(1 - xi) * (1 - 2 * xi), 4 * xi * (1 - xi), xi * (2 * xi - 1)])

    def E_at(self, z: np.ndarray, side: str = "below") -> np.ndarray:
        """Interpolated E at depths ``z`` (E is continuous, ``side`` only picks
        the element used at a vertex)."""
        z = np.atleast_1d(np.asarray(z, dtype=float))
        v = self.vertices
        e = np.searchsorted(v, z, side="right" if side == "below" else "left") - 1
        e = np.clip(e, 0, v.size - 2)
        xi = (z - v[e]) / (v[e + 1] - v[e])
        phi = self._basis(xi)
        conn = self._element_dofs()[e]
        return np.sum(phi * self.E[conn], axis=1)

    def sigma_at(self, z: np.ndarray, side: str = "below") -> np.ndarray:
        z = np.atleast_1d(np.asarray(z, dtype=float))
        e = np.searchsorted(self.vertices, z, side="right" if side == "below" else "left") - 1
        return self.elem_sigma[np.clip(e, 0, self.elem_sigma.size - 1)]

    def J_at(self, z: np.ndarray, side: str = "below") -> np.ndarray:
        """Current density sigma E (A/m^2). At an interface ``side`` selects the
        layer above or below (J jumps there; E does not)."""
        return self.sigma_at(z, side) * self.E_at(z, side)

    def _element_integrals(self, weight_power: int = 0) -> np.ndarray:
        """int_e z^power E dz on every element (Gauss quadrature, exact)."""
        v = self.vertices
        h = np.diff(v)
        xi = 0.5 * (_GX + 1.0)
        phi = self._basis(xi)  # (nq, p+1)
        Eq = self.E[self._element_dofs()] @ phi.T  # (ne, nq)
        zq = v[:-1, None] + h[:, None] * xi[None, :]
        return np.sum(Eq * zq**weight_power * (0.5 * _GW)[None, :], axis=1) * h

    def cumulative_current(self) -> np.ndarray:
        """Running integral int_0^z J dz' (A/m) at the element vertices."""
        return np.concatenate([[0.0], np.cumsum(self.elem_sigma * self._element_integrals())])

    def current_below_zmax(self) -> complex:
        """Analytic current in the half-space below z_max: sigma_N E(z_max) / Gamma_N."""
        return complex(self.elem_sigma[-1] * self.E[-1] / self.gamma_bottom)

    def total_current(self) -> complex:
        """int_0^inf J dz (A/m): mesh part plus the analytic half-space tail."""
        return complex(self.cumulative_current()[-1] + self.current_below_zmax())

    def H_vertices(self) -> np.ndarray:
        """H_y at the vertices from the integrated (Ampere) form
        H(z) = H0 - int_0^z (sigma + k^2/(i w mu0)) E dz', which converges faster
        than differentiating E. At k = 0 this is H0 minus the running current."""
        q = self.elem_sigma + self.k**2 / (1j * self.omega * MU0)
        return self.H0 - np.concatenate([[0.0], np.cumsum(q * self._element_integrals())])

    def centroid_depth(self) -> complex:
        """Current-weighted complex mean depth int z J / int J (over the mesh plus
        the analytic half-space tail). Equals p at k = 0 (return_current doc 1.6)."""
        g = self.gamma_bottom
        zN = self.zmax
        tail0 = self.current_below_zmax()
        tail1 = tail0 * (zN + 1.0 / g)  # int_{zN}^inf z e^{-g(z-zN)} dz = e.. (zN/g + 1/g^2)
        num = np.sum(self.elem_sigma * self._element_integrals(1)) + tail1
        return complex(num / self.total_current())


def solve_te1d(
    earth: LayeredEarth,
    T: float,
    k: float = 0.0,
    H0: complex = 1.0,
    degree: int = 2,
    vertices: np.ndarray | None = None,
    **mesh_kwargs,
) -> FEM1DSolution:
    """Assemble and solve the 1-D TE problem (see module docstring).

    ``vertices`` overrides the default :func:`layered_mesh`; it must contain
    every interface depth and end in the bottom half-space.
    """
    if degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")
    omega = 2.0 * np.pi / T
    v = layered_mesh(earth, T, k, **mesh_kwargs) if vertices is None else np.asarray(vertices, dtype=float)
    if v[0] != 0.0 or np.any(np.diff(v) <= 0):
        raise ValueError("vertices must start at 0 and increase")
    missing = [zi for zi in earth.interfaces if zi < v[-1] and not np.any(np.isclose(v, zi, rtol=0, atol=1e-6))]
    if missing:
        raise ValueError(f"mesh lacks vertices at interfaces {missing}")
    if v[-1] < (earth.interfaces[-1] if earth.n_layers > 1 else 0.0):
        raise ValueError("mesh must reach the bottom half-space")

    h = np.diff(v)
    zc = 0.5 * (v[1:] + v[:-1])
    sig_e = earth.sigma_at(zc)
    q = k * k + 1j * omega * MU0 * sig_e
    ne = h.size
    if degree == 1:
        Kl, Ml, ndof = _K1, _M1, ne + 1
        conn = np.column_stack([np.arange(ne), np.arange(1, ne + 1)])
        dofs = v.copy()
    else:
        Kl, Ml, ndof = _K2, _M2, 2 * ne + 1
        conn = np.column_stack([2 * np.arange(ne), 2 * np.arange(ne) + 1, 2 * np.arange(ne) + 2])
        dofs = np.empty(ndof)
        dofs[0::2], dofs[1::2] = v, zc
    local = Kl[None, :, :] / h[:, None, None] + (q * h)[:, None, None] * Ml[None, :, :]
    nl = conn.shape[1]
    rows = np.repeat(conn, nl, axis=1).ravel()
    cols = np.tile(conn, (1, nl)).ravel()
    A = sp.coo_matrix((local.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsc()
    g_bottom = complex(np.sqrt(k * k + 1j * omega * MU0 * earth.sigma[-1]))
    A = A + sp.coo_matrix(([g_bottom], ([ndof - 1], [ndof - 1])), shape=(ndof, ndof)).tocsc()
    b = np.zeros(ndof, dtype=complex)
    b[0] = 1j * omega * MU0 * H0
    E = spla.spsolve(A, b)
    return FEM1DSolution(earth, float(T), float(k), complex(H0), degree, v, sig_e, dofs, E, g_bottom)


def observed_orders(h: np.ndarray, err: np.ndarray) -> np.ndarray:
    """log(e_i / e_{i+1}) / log(h_i / h_{i+1}) between successive meshes."""
    h, err = np.asarray(h, float), np.asarray(err, float)
    return np.log(err[:-1] / err[1:]) / np.log(h[:-1] / h[1:])
