"""Local (1-D) approximations at a coast: electrojet_cim.local."""
import numpy as np
import pytest

from electrojet_cim.fields import field_from_exact_U_current, field_from_U_current
from electrojet_cim.local import (
    adjustment_distance,
    coast_effect_width,
    column_conductance,
    column_layers,
    local_seafloor_field,
    water_depth,
)
from electrojet_cim.spectral import SpectralGrid
from induction_fem import CoastModel, LayeredModel, ShelfModel, pv98_earth, shelf_steps

I0, L, H, T = 1e6, 1000e3, 110e3, 300.0
GRID = SpectralGrid(n=256, dx=20e3)
PV98 = [(100.0, 20e3), (2000.0, 30e3), (50.0, np.inf)]


def test_columns_follow_the_model():
    coast = CoastModel(pv98_earth(), coast_y=100e3)
    shelf = ShelfModel(pv98_earth(), shelf_steps(), coast_y=100e3)
    north = np.array([-200e3, 50e3, 150e3])
    np.testing.assert_array_equal(water_depth(coast, north), [4e3, 4e3, 0.0])
    np.testing.assert_array_equal(water_depth(shelf, north), [4e3, 200.0, 0.0])
    np.testing.assert_array_equal(water_depth(LayeredModel(pv98_earth()), north), 0.0)
    assert column_layers(coast, 0.0) == PV98
    assert column_layers(coast, 4e3) == [(0.3, 4e3), (100.0, 16e3), (2000.0, 30e3), (50.0, np.inf)]
    assert np.isclose(column_conductance(coast, 4e3), 4e3 / 0.3) and np.isclose(column_conductance(coast, 0.0), 200.0)
    with pytest.raises(ValueError):
        column_layers(coast, 25e3)


def test_local_exact_is_the_layered_solution_at_the_sea_floor():
    coast = CoastModel(pv98_earth(), coast_y=0.0)
    north, east = np.array([-300e3, -100e3, 100e3, 400e3]), np.array([0.0, 500e3])
    E = local_seafloor_field(coast, T, I0, L, H, north, east, "exact", grid=GRID)
    sea = column_layers(coast, 4e3)
    for i, (n, layers, z) in enumerate(((north[0], sea, 4e3), (north[1], sea, 4e3), (north[2], PV98, 0.0),
                                        (north[3], PV98, 0.0))):
        _, e = field_from_exact_U_current(I0, L, H, T, layers, n, east, z, grid=GRID)
        np.testing.assert_allclose(E[:, i], e, rtol=1e-10, atol=1e-14)


def test_local_cim_on_land_is_the_cim():
    model = LayeredModel(pv98_earth())
    north, east = np.linspace(-500e3, 500e3, 5), np.array([0.0, 300e3, 500e3])
    E = local_seafloor_field(model, T, I0, L, H, north, east, "cim")
    _, e = field_from_U_current(I0, L, H, T, PV98, north[:, None], east[None, :])
    np.testing.assert_allclose(E, e, rtol=1e-12)


def test_local_cim_under_the_ocean_is_close_to_local_exact():
    """CIM kernel error alone: the same 1-D column both ways (1.6 % of the peak, as on land)."""
    coast = CoastModel(pv98_earth(), coast_y=2000e3)  # all ocean here
    north, east = np.linspace(-800e3, 800e3, 17), np.array([0.0, 500e3])
    Ec = local_seafloor_field(coast, T, I0, L, H, north, east, "cim")
    Ee = local_seafloor_field(coast, T, I0, L, H, north, east, "exact", grid=SpectralGrid(n=1024, dx=20e3))
    assert np.max(np.abs(Ec - Ee)) < 0.025 * np.max(np.abs(Ee))
    with pytest.raises(ValueError):
        local_seafloor_field(coast, T, I0, L, H, north, east, "fem")


def test_coast_effect_width_and_adjustment_distance():
    x = np.linspace(-500e3, 500e3, 1001)
    err = 0.5 * np.exp(-np.abs(x) / 50e3)  # 10 % at 50 ln 5 = 80.5 km
    for side in ("sea", "land"):
        assert abs(coast_effect_width(x, err, 0.0, side) - 50e3 * np.log(5)) < 1e3
    assert coast_effect_width(x, 0.01 * np.ones_like(x), 0.0, "sea") == 0.0
    assert np.isnan(coast_effect_width(x, np.ones_like(x), 0.0, "land"))
    with pytest.raises(ValueError):
        coast_effect_width(x, err, 0.0, "air")
    assert adjustment_distance(200.0, 6e7) == pytest.approx(np.sqrt(1.2e10))
