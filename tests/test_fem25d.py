"""2.5-D FEM (finite electrojet over a layered earth) against independent references."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import sici

from electrojet_cim.fields import u_current_solution
from electrojet_cim.spectral import SpectralGrid
from induction_fem import MeshSpec, pv98_earth, u_current_map, u_current_stream_function_hat
from induction_fem.fem25d import DEFAULT_PERIOD

I0, L, H = 1e6, 1000e3, 110e3
PV98_LAYERS = [(100.0, 20e3), (2000.0, 30e3), (50.0, np.inf)]


def stream_function_transform(x: float, ky: float, Y: float = 2e8) -> float:
    """Numerical transform of psi = -(I0 / 2 pi) sgn(x) alpha(x, y) along y, where alpha
    is the angle the electrojet subtends at (x, y). psi is even in y, so this is
    2 int_0^inf psi cos(ky y) dy: finite-interval oscillatory quadrature up to Y, plus
    the tail with alpha ~ L |x| / y^2 in closed form (sine integral)."""

    def alpha(y):
        return np.arctan((y + L / 2) / abs(x)) - np.arctan((y - L / 2) / abs(x))

    edges = [0.0, L / 2, 2 * L, 10 * L, 1e8, Y]
    body = sum(quad(alpha, a, b, weight="cos", wvar=ky, limit=500)[0] for a, b in zip(edges[:-1], edges[1:]))
    tail = L * abs(x) * (np.cos(ky * Y) / Y - ky * (np.pi / 2 - sici(ky * Y)[0]))
    return -I0 / (2 * np.pi) * np.sign(x) * 2 * (body + tail)


@pytest.mark.parametrize("x", [-300e3, 50e3, 800e3])
@pytest.mark.parametrize("ky", [2e-7, 3e-6, 2e-5])
def test_stream_function_transform_matches_quadrature(x, ky):
    exact = u_current_stream_function_hat(x, ky, I0, L)
    assert abs(exact - stream_function_transform(x, ky)) < 1e-8 * I0 * L


def test_stream_function_jump_carries_the_electrojet():
    # J_east = -d psi / dx: psi^ drops by I0 * L across x = 0 at k_y = 0 (the integrated line current)
    jump = u_current_stream_function_hat(1.0, 0.0, I0, L) - u_current_stream_function_hat(-1.0, 0.0, I0, L)
    assert np.isclose(jump, -I0 * L)


def test_map_matches_exact_layered_solution():
    """Coarse 2.5-D FEM vs the exact 2-D Fourier solution (electrojet_cim.spectral) at 10 km depth."""
    north = np.arange(-800e3, 801e3, 100e3)
    east = np.arange(-1500e3, 1501e3, 100e3)
    fem = u_current_map(pv98_earth(), 300.0, I0, L, H, 10e3, north, east, spec=MeshSpec(R=1e8, h_prof=20e3),
                        k_max=5e-5)
    grid = SpectralGrid(n=1024, dx=DEFAULT_PERIOD / 1024)
    exact = u_current_solution(I0 + 0j, L, H, 300.0, PV98_LAYERS, depth=10e3, grid=grid)
    N, E = np.meshgrid(north, east, indexing="ij")
    E_ex = exact.at_points(N.ravel(), E.ravel(), which="E").reshape(2, *N.shape)
    for part in (np.real, np.imag):
        err = np.max(np.abs(part(fem.E) - part(E_ex))) / np.max(np.abs(part(E_ex)))
        assert err < 0.01
    # the earth current is horizontal and the map is the right size and depth
    assert fem.J.shape == (2, north.size, east.size) and fem.sigma == pytest.approx(0.01)


def test_map_rejects_depth_above_the_earth():
    with pytest.raises(ValueError, match="inside the earth"):
        u_current_map(pv98_earth(), 300.0, I0, L, H, 0.0, np.zeros(1), np.zeros(1))
