"""Coupled (E_y, H_y) 2.5-D FEM: the finite electrojet over a straight coast."""

import numpy as np
import pytest

from electrojet_cim.fields import return_current_across_midplane, u_current_solution
from electrojet_cim.spectral import SpectralGrid
from induction_fem import CoastModel, LayeredModel, LineSource, MeshSpec, build_mesh, pv98_earth, solve_line_current
from induction_fem.fem25d_coupled import (
    COUPLING,
    CoupledAssembler,
    element_fields,
    solve_wavenumber,
    u_current_coupled,
)

I0, L, H, T = 1e6, 1000e3, 110e3, 300.0
PV98_LAYERS = [(100.0, 20e3), (2000.0, 30e3), (50.0, np.inf)]
COARSE = MeshSpec(R=1e8, h_prof=25e3, n_skin=3.0)
COAST = MeshSpec(R=1e8, h_prof=25e3)  # 4 elements per skin depth: the ocean has three rows


def _coast_mesh(coast=0.0, spec=COAST):
    model = CoastModel(pv98_earth(), coast_y=coast)
    omega = 2.0 * np.pi / T
    x, z = build_mesh(model, T, LineSource(h=H, I=I0), spec)
    xc, zc = 0.5 * (x[1:] + x[:-1]), 0.5 * (z[1:] + z[:-1])
    Xc, Zc = np.meshgrid(xc, zc, indexing="ij")
    return model, omega, x, z, np.where(Zc > 0, model.sigma(Xc, Zc), 0.0)


def test_coupling_element_matrix_is_exact_and_size_free():
    """int (d_x phi_i d_z phi_j - d_z phi_i d_x phi_j) by Gauss quadrature on a 3 x 0.5 element."""
    hx, hz = 3.0, 0.5
    gp = 0.5 * (1.0 + np.array([-1.0, 1.0]) / np.sqrt(3.0))
    ref = np.zeros((4, 4))
    for sx in gp:
        for sz in gp:
            X, dX = np.array([1 - sx, sx]), np.array([-1.0, 1.0]) / hx
            Z, dZ = np.array([1 - sz, sz]), np.array([-1.0, 1.0]) / hz
            ddx = np.kron(dX, Z)  # local node l = 2 a + b
            ddz = np.kron(X, dZ)
            ref += 0.25 * hx * hz * (np.outer(ddx, ddz) - np.outer(ddz, ddx))
    assert np.allclose(COUPLING, ref, atol=1e-14)
    assert np.allclose(COUPLING, -COUPLING.T)


def test_system_is_complex_symmetric():
    _, omega, x, z, sigma = _coast_mesh()
    A = CoupledAssembler(x, z, sigma, omega).matrix(3e-6)
    assert abs(A - A.T).max() <= 1e-12 * abs(A).max()


def test_small_wavenumber_limit_is_the_2d_coast():
    """As k_y -> 0 the coupled E_y tends to fem2d's E-polarization by the line current I0 L."""
    model, omega, x, z, sigma = _coast_mesh()
    ky = 1e-9
    Ey, _, res = solve_wavenumber(x, z, sigma, omega, ky, I0, L, H)
    line = solve_line_current(model, T, LineSource(h=H, I=I0 * L), mesh=(x, z))
    j0, sel = int(np.flatnonzero(z == 0)[0]), np.abs(x) < 1.5e6
    scale = np.sin(ky * L / 2) / ky / (L / 2)
    err = np.max(np.abs(Ey[sel, j0] / scale - line.E[sel, j0])) / np.max(np.abs(line.E[sel, j0]))
    assert res < 1e-12 and err < 3e-3


@pytest.fixture(scope="module")
def coast_fields():
    model, omega, x, z, sigma = _coast_mesh()
    ky = 3e-6
    Ey, Hy, _ = solve_wavenumber(x, z, sigma, omega, ky, I0, L, H)
    return x, z, sigma, element_fields(x, z, sigma, omega, ky, Ey, Hy)


def _coast_normal_current(x, z, J, depth):
    """sigma E_x extrapolated to the coast (x = 0) from two element columns on each side."""
    ic = int(np.flatnonzero(x == 0.0)[0])
    j = int(np.searchsorted(z, depth)) - 1
    xc = 0.5 * (x[1:] + x[:-1])
    ocean = J[ic - 1, j] + (J[ic - 1, j] - J[ic - 2, j]) * (0 - xc[ic - 1]) / (xc[ic - 1] - xc[ic - 2])
    land = J[ic, j] + (J[ic + 1, j] - J[ic, j]) * (0 - xc[ic]) / (xc[ic + 1] - xc[ic])
    return ocean, land


def test_normal_current_is_continuous_across_the_coast(coast_fields):
    """Charge conservation at the coast: sigma E_x is continuous although sigma jumps 333-fold."""
    x, z, sigma, E = coast_fields
    Jx = sigma * E[0]
    # the middle of the three ocean rows: the rows beside the corners (z = 0 and 4 km) carry
    # the corner singularities and converge more slowly
    ocean, land = _coast_normal_current(x, z, Jx, 2e3)
    assert abs(ocean - land) < 0.02 * abs(land)
    assert np.max(np.abs(Jx)) > 0


def test_current_leaves_the_surface_horizontally(coast_fields):
    """J_z = 0 at the insulating surface: small in the top element row."""
    x, z, sigma, E = coast_fields
    j0 = int(np.flatnonzero(z == 0)[0])
    Jh = np.hypot(np.abs(sigma[:, j0] * E[0, :, j0]), np.abs(sigma[:, j0] * E[1, :, j0]))
    assert np.max(np.abs(sigma[:, j0] * E[2, :, j0])) < 0.01 * np.max(Jh)


def test_layered_limit_matches_exact_solution():
    """Over a layered earth the coupled form must reproduce the exact 2-D Fourier solution:
    depth-integrated current maps, and the current crossing the electrojet's midplane."""
    period = 512 * 20e3
    sol = u_current_coupled(LayeredModel(pv98_earth()), T, I0, L, H, spec=COARSE, k_max=5e-5, period=period)
    exact = u_current_solution(I0 + 0j, L, H, T, PV98_LAYERS, grid=SpectralGrid(n=512, dx=20e3))
    X, Y, K = exact.integrated_current_on_grid()
    ix = np.flatnonzero((np.abs(X[0]) <= 800e3) & (np.round(X[0] / 100e3) == X[0] / 100e3))
    iy = np.flatnonzero((np.abs(Y[:, 0]) <= 1500e3) & (np.round(Y[:, 0] / 100e3) == Y[:, 0] / 100e3))
    K_ex = K[:, iy][:, :, ix].transpose(0, 2, 1)  # (2, n_north, n_east)
    K_fem = sol.sheet_current(X[0, ix], Y[iy, 0])
    for part in (np.real, np.imag):
        assert np.max(np.abs(part(K_fem) - part(K_ex))) < 0.01 * np.max(np.abs(part(K_ex)))
    # The reference gives its k = 0 Fourier cell the angular average I0 L / 2 (spectral.py); a row of
    # electrojets a period apart has I0 L, which adds a uniform -I0 L / (2 P^2) to K_east.
    W = np.array([100e3, 300e3, 1000e3])
    ref = return_current_across_midplane(exact, W) / I0 - L / (2 * period**2) * 2 * W
    assert np.max(np.abs(sol.current_within(W) - ref)) < 2e-3
    assert sol.info["max_residual"] < 1e-12


def test_te_only_breaks_current_conservation_at_the_coast():
    """The inductive-only approximation puts sigma * curl(F z) across the coast, so its normal
    current jumps by the conductivity contrast; the coupled form does not."""
    model, omega, x, z, sigma = _coast_mesh()
    sol = u_current_coupled(model, T, I0, L, H, spec=COAST, k_max=2e-6, te_only=True)
    ic = int(np.flatnonzero(x == 0.0)[0])
    Kn = sol.K_hat["all"][1:, 0]
    assert np.all(np.abs(Kn[:, ic - 1]) > 5 * np.abs(Kn[:, ic]))


def test_coast_current_needs_a_coast():
    sol = u_current_coupled(LayeredModel(pv98_earth()), T, I0, L, H, spec=COARSE, k_max=1e-6)
    with pytest.raises(ValueError, match="no coast"):
        sol.coast_current(np.zeros(1))
    with pytest.raises(ValueError, match="positive"):
        solve_wavenumber(sol.x, sol.z, sol.sigma, 2 * np.pi / T, 0.0, I0, L, H)
