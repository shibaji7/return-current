"""Continental shelf (fem2d.ShelfModel) in the coupled 2.5-D FEM: geometry and validation."""

import numpy as np
import pytest

from electrojet_cim.fields import u_current_solution
from electrojet_cim.spectral import SpectralGrid
from induction_fem import (
    CoastModel,
    LineSource,
    MeshSpec,
    ShelfModel,
    build_mesh,
    pv98_earth,
    shelf_steps,
)
from induction_fem.fem25d_coupled import u_current_coupled

I0, L, H, T = 1e6, 1000e3, 110e3, 300.0
COARSE = MeshSpec(R=1e8, h_prof=25e3, n_skin=3.0)
SEA = MeshSpec(R=1e8, h_prof=25e3, n_skin=8.0)
FAST = dict(k_max=5e-5, period=512 * 20e3)


def test_shelf_steps_and_water_depth():
    steps = shelf_steps()
    assert steps == ((0.0, 200.0), (100e3, 675.0), (112.5e3, 1625.0), (125e3, 2575.0), (137.5e3, 3525.0),
                     (150e3, 4000.0))
    assert shelf_steps(width=0.0)[0] == (0.0, 675.0)
    assert shelf_steps(slope_width=0.0) == ((0.0, 200.0), (100e3, 4000.0))
    m = ShelfModel(pv98_earth(), steps, coast_y=300e3)
    y = np.array([400e3, 300e3 + 1, 300e3 - 1, 300e3 - 99e3, 300e3 - 101e3, 300e3 - 140e3, 0.0, -5e6])
    np.testing.assert_array_equal(m.water_depth(y), [0, 0, 200, 200, 675, 3525, 4000, 4000])
    assert m.y_lines[0] == 300e3  # the coastline first: coast_current uses it
    assert m.surface_materials() == [0.01, 1 / 0.3]
    for bad in (((10.0, 200.0),), ((0.0, 200.0), (50e3, 100.0)), ((0.0, 0.0),), ((0.0, 200.0), (1e3, 25e3))):
        with pytest.raises(ValueError):
            ShelfModel(pv98_earth(), bad)


def test_one_step_shelf_is_the_coast():
    """With a single 4 km step the shelf model is CoastModel: same mesh, same conductivity."""
    coast, shelf = CoastModel(pv98_earth(), coast_y=200e3), ShelfModel(pv98_earth(), ((0.0, 4e3),), coast_y=200e3)
    src = LineSource(h=H, I=I0)
    (x1, z1), (x2, z2) = build_mesh(coast, T, src, SEA), build_mesh(shelf, T, src, SEA)
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(z1, z2)
    X, Z = np.meshgrid(0.5 * (x1[1:] + x1[:-1]), 0.5 * (z1[1:] + z1[:-1]), indexing="ij")
    np.testing.assert_array_equal(coast.sigma(X, Z), shelf.sigma(X, Z))
    np.testing.assert_array_equal(coast.ocean_mask(X, Z), shelf.ocean_mask(X, Z))


def test_shelf_interfaces_lie_on_mesh_lines():
    """Every step edge and water depth is a mesh line, and the shelf water holds at least two rows."""
    model = ShelfModel(pv98_earth(), shelf_steps(), coast_y=0.0)
    x, z = build_mesh(model, T, LineSource(h=H, I=I0), COARSE)
    assert all(np.any(x == yl) for yl in model.y_lines)
    assert all(np.any(z == zl) for zl in model.z_lines)
    assert np.count_nonzero((z > 0) & (z < 200.0)) >= 1  # two or more rows in [0, 200 m]


@pytest.fixture(scope="module")
def shallow_sea():
    """A 200 m sea everywhere (coastline beyond the box) on PV98."""
    model = ShelfModel(pv98_earth(), ((0.0, 200.0),), coast_y=1e9)
    sol = u_current_coupled(model, T, I0, L, H, spec=SEA, **FAST)
    layers = [(0.3, 200.0), (100.0, 19.8e3), (2000.0, 30e3), (50.0, np.inf)]
    exact = u_current_solution(I0 + 0j, L, H, T, layers, depth=200.0, grid=SpectralGrid(n=512, dx=20e3))
    return sol, exact


def test_shallow_sea_floor_field_matches_exact_solution(shallow_sea):
    """Two element rows in 200 m of water (z_caps) give the sea-floor field to 1 % of its peak."""
    sol, exact = shallow_sea
    X, Y = exact.on_grid()[:2]
    ix = np.flatnonzero((np.abs(X[0]) <= 800e3) & (np.round(X[0] / 100e3) == X[0] / 100e3))
    iy = np.flatnonzero((np.abs(Y[:, 0]) <= 1500e3) & (np.round(Y[:, 0] / 100e3) == Y[:, 0] / 100e3))
    E_ex = exact.on_grid()[3][:, iy][:, :, ix].transpose(0, 2, 1)
    E_fem = sol.seafloor_field(X[0, ix], Y[iy, 0])
    assert np.all(sol.seafloor_depth == 200.0)
    for part in (np.real, np.imag):
        assert np.max(np.abs(part(E_fem) - part(E_ex))) < 0.01 * np.max(np.abs(E_ex))


@pytest.fixture(scope="module")
def shelf():
    model = ShelfModel(pv98_earth(), shelf_steps(), coast_y=0.0)
    return u_current_coupled(model, T, I0, L, H, spec=COARSE, k_max=2e-5, sections=(0.0, 500e3),
                             depths=(100.0, 30e3))


def test_shelf_sections_integrate_to_the_sheet_current(shelf):
    hz = np.diff(shelf.z)[None, None, :]
    for y in (0.0, 500e3):
        E = shelf.section(y)
        K = (shelf.sigma[None] * E[:2] * hz).sum(axis=2)
        Km = shelf.sheet_current(shelf.xc, [y])[:, :, 0]
        assert np.max(np.abs(K - Km)) < 1e-12 * np.max(np.abs(Km))
    row, _ = shelf.E_depths[100.0]
    assert np.all(shelf.sigma[shelf.xc < 0, row] == 1 / 0.3) and np.all(shelf.sigma[shelf.xc > 0, row] == 0.01)


def test_no_net_current_crosses_a_plane_across_the_electrojet(shelf):
    """Charge conservation, i k_y int int J_east dx dz = 0: for each k_y > 0 the net current along
    the electrojet vanishes, coast and shelf notwithstanding. The k_y = 0 term is the infinite
    line's return, -I0 L within the box error of fem2d (docs/05 §5.3)."""
    net = (shelf.K_hat["all"][:, 1] * np.diff(shelf.x)[None]).sum(axis=1)
    gross = (np.abs(shelf.K_hat["all"][:, 1]) * np.diff(shelf.x)[None]).sum(axis=1)
    assert np.all(np.abs(net[1:]) < 1e-9 * gross[1:])  # 5e-12 here: the discrete form conserves charge
    assert abs(net[0] / (I0 * L) + 1.0) < 0.01


def test_stream_function_gives_the_current_over_a_shelf(shelf):
    """K = (d psi/d east, -d psi/d north): psi comes from K_north alone, so this
    checks that no current is lost across the coast and the steps (div K = 0).
    Within 10 km of a step the finite difference straddles the jump in K_east."""
    model = shelf.model
    north = shelf.xc[np.abs(shelf.xc) < 800e3]
    east = np.linspace(-1500e3, 1500e3, 301)
    psi = shelf.stream_function(north, east).real
    K = shelf.sheet_current(north, east).real
    peak = np.max(np.abs(K))
    d_east = np.gradient(psi, east, axis=1)
    d_north = np.gradient(psi, north, axis=0)
    assert np.max(np.abs(d_east - K[0])[:, 1:-1]) < 1e-3 * peak
    far = np.all(np.abs(north[:, None] - np.array(model.y_lines)[None]) > 10e3, axis=1)
    assert np.max(np.abs(-d_north - K[1])[far][:, 1:-1]) < 5e-3 * peak


def test_thin_sheet_matches_the_fem_over_a_shelf(shelf):
    """The thin-sheet model (docs/07 §7.6) on the same shelf: the sea as a sheet of
    conductance depth/rho_w on PV98. All the earth current agrees with the FEM's,
    the 4 km ocean (0.8 sea-water skin depths) notwithstanding. The gauges differ
    by a constant and the FEM's periodic I0 L x/P^2 (fitted and removed). On a
    finer grid and mesh (scripts/make_atlantic_figures.py --check) they agree to
    1.4 % of the peak."""
    from electrojet_cim.spectral import u_current_spectrum  # noqa: PLC0415
    from electrojet_cim.thin_sheet import solve_thin_sheet  # noqa: PLC0415

    grid = SpectralGrid(n=512, dx=10e3)
    c = grid.sorted_coords()
    S = np.broadcast_to(shelf.model.water_depth(c) / 0.3, (grid.n, grid.n)).copy()  # [east, north]
    ts = solve_thin_sheet(grid, *u_current_spectrum(grid, I0, L), H, T,
                          [(100.0, 20e3), (2000.0, 30e3), (50.0, np.inf)], S, tol=1e-6)
    keep_n, keep_e = np.abs(c) <= 1000e3, np.abs(c) <= 1500e3
    north, east = c[keep_n], c[keep_e]
    psi_fem = shelf.stream_function(north, east).real
    psi_ts = ts.psi.real[keep_e][:, keep_n].T
    A = np.stack([np.ones(north.size), north], axis=1)
    diff = psi_ts - psi_fem
    coef, *_ = np.linalg.lstsq(A, diff, rcond=None)
    resid = diff - A @ coef
    peak = np.max(np.abs(psi_fem))
    assert np.max(np.abs(resid)) < 0.04 * peak  # 2.9 %, on the slope: 10 km cells, coarse FEM mesh
    assert np.max(np.abs(resid[np.abs(north) > 300e3])) < 0.005 * peak  # 0.2 %
