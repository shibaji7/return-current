"""Stream functions behind the return-current illustrations.

The Fukushima-equivalent ionospheric current and the induced earth current are
both horizontal and divergence-free, so each is J = (d_y psi, -d_x psi) and its
streamlines are contours of psi. These tests check the analytic psi of the
equivalent system (circular arcs through the ends) against the spectral source
and the earth's psi against its current.
"""
from __future__ import annotations

import numpy as np
import pytest

from electrojet_cim.cim import equivalent_stream_function
from electrojet_cim.fields import u_current_solution
from electrojet_cim.spectral import SpectralGrid, stream_function_hat, u_current_spectrum

I0, L, H, T = 1e6, 1e6, 110e3, 300.0
LAYERS = [(100.0, 20e3), (2000.0, 30e3), (50.0, float("inf"))]
GRID = SpectralGrid(n=1024, dx=20e3)


def test_equivalent_psi_jumps_by_the_line_current_across_the_electrojet() -> None:
    y = np.linspace(-0.45 * L, 0.45 * L, 7)
    eps = 1.0
    jump = equivalent_stream_function(I0, L, eps, y) - equivalent_stream_function(I0, L, -eps, y)
    assert np.allclose(jump, -I0, rtol=1e-5)  # J_y = -d_x psi = +I0 delta(x)
    # continuous across the y axis beyond the ends, and zero there
    y_out = np.array([-3 * L, -0.6 * L, 0.6 * L, 3 * L])
    assert np.allclose(equivalent_stream_function(I0, L, eps, y_out), 0.0, atol=1e-5 * I0)
    assert np.allclose(equivalent_stream_function(I0, L, -eps, y_out), 0.0, atol=1e-5 * I0)


def test_equivalent_psi_gives_the_radial_currents_and_closes_westward() -> None:
    """d_y psi, -d_x psi = radial inflow into A plus outflow from B (PV98 Fig. 2)."""
    rng = np.random.default_rng(1)
    x = rng.uniform(-2e6, 2e6, 50)
    y = rng.uniform(-2e6, 2e6, 50)
    x = np.where(np.abs(x) < 50e3, 50e3, x)  # keep off the line
    d = 1.0
    jx = (equivalent_stream_function(I0, L, x, y + d) - equivalent_stream_function(I0, L, x, y - d)) / (2 * d)
    jy = -(equivalent_stream_function(I0, L, x + d, y) - equivalent_stream_function(I0, L, x - d, y)) / (2 * d)
    expect = np.zeros((2, x.size))
    for sign, yc in ((-1.0, -0.5 * L), (1.0, 0.5 * L)):
        rx, ry = x, y - yc
        r2 = rx * rx + ry * ry
        expect += sign * I0 / (2 * np.pi) * np.stack([rx, ry]) / r2
    assert np.allclose(np.stack([jx, jy]), expect, rtol=1e-6, atol=1e-9)
    # north and south of the electrojet the equivalent current returns west
    far = np.array([1.5e6, -1.5e6])
    jy_far = -(equivalent_stream_function(I0, L, far + d, 0.0) - equivalent_stream_function(I0, L, far - d, 0.0)) / (2 * d)
    assert np.all(jy_far < 0)


def _source_psi_error(grid: SpectralGrid, margin: float) -> float:
    jx, jy = u_current_spectrum(grid, I0, L)
    psi = np.fft.fftshift(np.fft.ifft2(stream_function_hat(grid, jx, jy))).real / grid.dx**2
    c = grid.sorted_coords()
    X, Y = np.meshgrid(c, c)  # [iy, ix]: X north, Y east
    exact = equivalent_stream_function(I0, L, X, Y)
    near = (np.abs(X) < margin) & (np.abs(Y) < 0.5 * L + margin)
    window = (np.abs(X) < 2e6) & (np.abs(Y) < 2e6) & ~near
    diff = (psi - exact)[window]
    diff -= np.median(diff)  # psi is defined up to a constant
    return float(np.max(np.abs(diff)) / I0)


def test_spectral_psi_of_the_source_matches_the_analytic_arcs() -> None:
    """Away from the line the spectral psi is the analytic one to about 1 %;
    the error sits next to the end points (sampled point sources) and halves
    with the grid spacing."""
    coarse = _source_psi_error(GRID, 150e3)
    fine = _source_psi_error(SpectralGrid(n=2048, dx=10e3), 150e3)
    assert coarse < 0.02
    assert fine < 0.6 * coarse


@pytest.mark.parametrize("depth", [0.0, 10e3, 60e3])
def test_earth_psi_reproduces_the_earth_current(depth: float) -> None:
    sol = u_current_solution(I0, L, H, T, LAYERS, depth=depth, grid=GRID)
    for which, (jx, jy) in (("J", sol.sigma * sol.e_hat), ("K", sol.k_integrated)):
        psi_hat = stream_function_hat(GRID, jx, jy)
        kx, ky = GRID.wavenumbers()
        nonzero = (kx != 0) | (ky != 0)
        scale = np.max(np.abs(jy))
        assert np.max(np.abs((1j * ky * psi_hat - jx)[nonzero])) < 1e-10 * scale
        assert np.max(np.abs((-1j * kx * psi_hat - jy)[nonzero])) < 1e-10 * scale
        X, Y, psi = sol.stream_function_on_grid(which)
        assert psi.shape == X.shape and np.all(np.isfinite(psi))


def test_stream_function_rejects_unknown_quantity() -> None:
    sol = u_current_solution(I0, L, H, T, LAYERS, depth=0.0, grid=SpectralGrid(n=64, dx=50e3))
    with pytest.raises(ValueError):
        sol.stream_function_on_grid("E")
