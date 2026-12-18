"""Coupled (E_y, H_y) 2.5-D FEM: the finite electrojet over a straight coast."""

import numpy as np
import pytest

from electrojet_cim.fields import return_current_across_midplane, u_current_solution
from electrojet_cim.spectral import SpectralGrid
from induction_fem import CoastModel, LayeredModel, LineSource, MeshSpec, build_mesh, pv98_earth, solve_line_current
from induction_fem.fem2d import LayeredEarth
from induction_fem.fem25d_coupled import (
    COUPLING,
    CoupledAssembler,
    element_fields,
    line_seafloor,
    solve_wavenumber,
    u_current_coupled,
)

I0, L, H, T = 1e6, 1000e3, 110e3, 300.0
PV98_LAYERS = [(100.0, 20e3), (2000.0, 30e3), (50.0, np.inf)]
COARSE = MeshSpec(R=1e8, h_prof=25e3, n_skin=3.0)
COAST = MeshSpec(R=1e8, h_prof=25e3)  # 4 elements per skin depth: the ocean has three rows
SEA = MeshSpec(R=1e8, h_prof=25e3, n_skin=8.0)  # six rows in the ocean, as the sea-floor field needs
FAST = dict(k_max=5e-5, period=512 * 20e3)  # with the exact solution on SpectralGrid(n=512, dx=20e3)
SECTIONS = (0.0, 300e3)
DEPTHS = (0.0, 30e3, 80e3)
OCEAN_LAYERS = [(0.3, 4e3), (100.0, 16e3), (2000.0, 30e3), (50.0, np.inf)]


def _on_map(exact):
    """The exact solution's grid points every 100 km within |x| <= 800 km, |y| <= 1500 km."""
    X, Y = exact.on_grid()[:2]
    ix = np.flatnonzero((np.abs(X[0]) <= 800e3) & (np.round(X[0] / 100e3) == X[0] / 100e3))
    iy = np.flatnonzero((np.abs(Y[:, 0]) <= 1500e3) & (np.round(Y[:, 0] / 100e3) == Y[:, 0] / 100e3))
    return X[0, ix], Y[iy, 0], ix, iy


def _exact_E(exact, ix, iy):
    return exact.on_grid()[3][:, iy][:, :, ix].transpose(0, 2, 1)  # (2, n_north, n_east)


@pytest.fixture(scope="module")
def layered():
    sol = u_current_coupled(LayeredModel(pv98_earth()), T, I0, L, H, spec=COARSE, sections=SECTIONS, depths=DEPTHS,
                            **FAST)
    return sol, u_current_solution(I0 + 0j, L, H, T, PV98_LAYERS, grid=SpectralGrid(n=512, dx=20e3))


@pytest.fixture(scope="module")
def uniform_ocean():
    """A 4 km ocean everywhere on PV98: its sea floor at 4 km is the top of the solid earth."""
    model = LayeredModel(LayeredEarth(rho=(0.3, 100.0, 2000.0, 50.0), thickness=(4e3, 16e3, 30e3)))
    water = lambda x, z: z < 4e3  # noqa: E731
    sol = u_current_coupled(model, T, I0, L, H, spec=SEA, water=water, **FAST)
    exact = u_current_solution(I0 + 0j, L, H, T, OCEAN_LAYERS, depth=4e3, grid=SpectralGrid(n=512, dx=20e3))
    return sol, exact, water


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


def test_layered_limit_matches_exact_solution(layered):
    """Over a layered earth the coupled form must reproduce the exact 2-D Fourier solution:
    depth-integrated current maps, and the current crossing the electrojet's midplane."""
    sol, exact = layered
    period = FAST["period"]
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


def test_land_surface_field_matches_exact_solution(layered):
    """Without water the top of the solid earth is the ground surface. E_north there needs
    d_z H_y at an element edge: extrapolated from two rows it is good to 0.1 %, while one
    row (the element-centre value) is 3-4 % out."""
    sol, exact = layered
    north, east, ix, iy = _on_map(exact)
    E_ex, E_fem = _exact_E(exact, ix, iy), sol.seafloor_field(north, east)
    assert np.all(sol.seafloor_depth == 0.0)
    for part in (np.real, np.imag):
        assert np.max(np.abs(part(E_fem) - part(E_ex))) < 0.01 * np.max(np.abs(E_ex))


def test_seafloor_field_under_a_uniform_ocean_matches_exact_solution(uniform_ocean):
    """At the sea floor under 4 km of 0.3 ohm m water. With six element rows in the ocean the
    field is good to 0.5 % of its peak; three rows (the default mesh) leave Im E_east 1.4 % out."""
    sol, exact, _ = uniform_ocean
    north, east, ix, iy = _on_map(exact)
    E_ex, E_fem = _exact_E(exact, ix, iy), sol.seafloor_field(north, east)
    assert np.all(sol.seafloor_depth == 4e3)
    for part in (np.real, np.imag):
        assert np.max(np.abs(part(E_fem) - part(E_ex))) < 0.01 * np.max(np.abs(E_ex))


def test_infinite_line_seafloor_is_the_zero_wavenumber_term(uniform_ocean):
    """line_seafloor of fem2d's line current I0 L on the same mesh is the k_y = 0 term."""
    sol, _, water = uniform_ocean
    line = solve_line_current(sol.model, T, LineSource(h=H, I=I0 * L), mesh=(sol.x, sol.z))
    xc, E = line_seafloor(line, water=water)
    np.testing.assert_allclose(xc, sol.xc)
    np.testing.assert_allclose(E, sol.seafloor_hat[0, 1], rtol=1e-12, atol=0)
    assert np.all(sol.seafloor_hat[0, 0] == 0.0)


def test_sections_integrate_to_the_sheet_current(layered):
    """int sigma E dz over each column of a section is the K map at that y; on the midplane
    E_north and E_down vanish (they are odd in y)."""
    sol, _ = layered
    hz = np.diff(sol.z)[None, None, :]
    for y in SECTIONS:
        E = sol.section(y)
        K = (sol.sigma[None] * E[:2] * hz).sum(axis=2)
        Km = sol.sheet_current(sol.xc, [y])[:, :, 0]
        assert np.max(np.abs(K - Km)) < 1e-12 * np.max(np.abs(Km))
    assert np.all(sol.section(0.0)[[0, 2]] == 0.0)
    with pytest.raises(KeyError, match="no section"):
        sol.section(123e3)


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


def test_depth_slices_are_the_section_rows(layered):
    """A depth slice at y is the row of the section at y that holds that depth; J = sigma E."""
    sol, _ = layered
    for d in DEPTHS:
        (row, _), zc = sol.E_depths[d], sol.slice_depth(d)
        assert sol.z[row] <= d < sol.z[row + 1] and sol.z[row] < zc < sol.z[row + 1]
        for y in SECTIONS:
            E = sol.depth_slice(d, sol.xc, [y])[:, :, 0]
            assert np.max(np.abs(E - sol.section(y)[:, :, row])) < 1e-12 * np.max(np.abs(E))
            J = sol.depth_slice(d, sol.xc, [y], current=True)[:, :, 0]
            np.testing.assert_allclose(J, sol.sigma[:, row] * E, rtol=1e-13, atol=0)
    with pytest.raises(KeyError, match="no slice"):
        sol.depth_slice(1.0, sol.xc, [0.0])
    with pytest.raises(ValueError, match="not in the earth"):
        u_current_coupled(LayeredModel(pv98_earth()), T, I0, L, H, spec=COARSE, k_max=1e-6, depths=[-5.0])


def test_depth_slice_matches_exact_solution(layered):
    """Horizontal E on a map at depth, against the exact solution at the slice's sampling depth."""
    sol, _ = layered
    for d in (30e3, 80e3):
        exact = u_current_solution(I0 + 0j, L, H, T, PV98_LAYERS, depth=sol.slice_depth(d),
                                   grid=SpectralGrid(n=512, dx=20e3))
        north, east, ix, iy = _on_map(exact)
        E_ex, E_fem = _exact_E(exact, ix, iy), sol.depth_slice(d, north, east)[:2]
        for part in (np.real, np.imag):
            assert np.max(np.abs(part(E_fem) - part(E_ex))) < 0.02 * np.max(np.abs(E_ex))


def test_stream_function_matches_exact_solution(layered):
    """psi of K against the exact solution's. The reference repeats the
    electrojet along x as well, which removes the uniform current I0 L / P^2
    (east) from its psi: the two differ by exactly I0 L x / P^2."""
    sol, exact = layered
    period = FAST["period"]
    X, Y, psi = exact.stream_function_on_grid("K")
    ix = np.flatnonzero((np.abs(X[0]) <= 800e3) & (np.round(X[0] / 100e3) == X[0] / 100e3))
    iy = np.flatnonzero((np.abs(Y[:, 0]) <= 1500e3) & (np.round(Y[:, 0] / 100e3) == Y[:, 0] / 100e3))
    north, east = X[0, ix], Y[iy, 0]
    psi_ex = psi[iy][:, ix].T + (I0 * L / period**2 * north)[:, None]
    psi_fem = sol.stream_function(north, east)
    assert np.max(np.abs(psi_fem - psi_ex)) < 0.005 * np.max(np.abs(psi_ex))
