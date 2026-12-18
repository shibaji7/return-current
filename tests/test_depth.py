"""Depth structure of the induced current (docs/06): the two exact results and the metrics."""
from __future__ import annotations

import numpy as np
import pytest

from electrojet_cim.depth import (
    current_below,
    decay_and_phase_rates,
    depth_quantiles,
    effective_skin_depth,
    first_reversal,
    k0_midplane_current,
    net_current_across_midplane,
    plane_wave_transfer,
    semi_major,
    skin_depth,
)
from electrojet_cim.spectral import (
    SpectralGrid,
    sheet_fields_at_depths,
    solve_sheet,
    u_current_spectrum,
)
from return_current.earth_model import two_layer_fields

I0, L, H, T = 1e6, 1e6, 110e3, 300.0
PV98 = [(100.0, 20e3), (2000.0, 30e3), (50.0, float("inf"))]


@pytest.mark.parametrize("rho", [1.0, 100.0, 1000.0])
def test_a_finite_source_decays_faster_than_it_turns(rho: float) -> None:
    """(T1): a b = 1/delta^2, a >= 1/delta >= b, so exp(-pi a/b) <= exp(-pi)."""
    delta = skin_depth(rho, T)
    k = np.concatenate([[0.0], np.logspace(-4, 2, 400) / delta])
    a, b = decay_and_phase_rates(k, rho, T)
    assert np.allclose(a * b, 1.0 / delta**2, rtol=1e-12)
    assert np.all(a >= 1.0 / delta * (1 - 1e-12)) and np.all(b <= 1.0 / delta * (1 + 1e-12))
    assert np.isclose(a[0], 1.0 / delta) and np.isclose(b[0], 1.0 / delta)
    ratio = np.exp(-np.pi * a / b)
    assert np.all(ratio <= np.exp(-np.pi) * (1 + 1e-12)) and np.all(np.diff(ratio) <= 1e-15)


def test_effective_skin_depth_is_delta_for_a_uniform_earth() -> None:
    assert np.isclose(effective_skin_depth([(100.0, float("inf"))], T), skin_depth(100.0, T), rtol=1e-12)
    assert np.isclose(effective_skin_depth(PV98, T), 2 * 56.76e3, rtol=1e-3)


def test_plane_wave_transfer_matches_the_two_layer_solution() -> None:
    rho1, rho2, d = 10.0, 3000.0, 10e3
    f = two_layer_fields(rho1, rho2, d, T)
    z = np.array([0.0, 3e3, 9.99e3, 10e3, 40e3])
    from return_current.currents import electric_field
    expect = electric_field(f, z) / electric_field(f, np.array([0.0]))[0]
    assert np.allclose(plane_wave_transfer([(rho1, d), (rho2, float("inf"))], T, z), expect, rtol=1e-10)


def test_metrics_reproduce_the_plane_wave_values() -> None:
    delta = skin_depth(100.0, T)
    z = np.linspace(0.0, 30 * delta, 300_001)
    J = np.exp(-(1 + 1j) * z / delta)
    z50, z90 = depth_quantiles(z, np.abs(J))
    assert np.isclose(z50, delta * np.log(2), rtol=1e-6) and np.isclose(z90, delta * np.log(10), rtol=1e-6)
    zr, ratio = first_reversal(z, J)
    assert np.isclose(zr, np.pi * delta, rtol=1e-6) and np.isclose(ratio, np.exp(-np.pi), rtol=1e-5)
    assert first_reversal(z[:10], J[:10]) is None
    assert first_reversal(z, J, ref="peak") == first_reversal(z, J)  # the peak is at the surface
    # a weak, shifted surface current above a strong one: the peak reference ignores the top
    J2 = np.where(z < delta, 0.01 * np.exp(1j), np.exp(-(1 + 1j) * (z - delta) / delta))
    zr2, ratio2 = first_reversal(z, J2, ref="peak")
    assert np.isclose(zr2, delta + np.pi * delta, rtol=1e-4)  # the peak sample sits up to one step past delta
    assert np.isclose(ratio2, np.exp(-np.pi), rtol=1e-4)
    with pytest.raises(ValueError):
        first_reversal(z, J, ref="bottom")


def test_semi_major_is_the_largest_magnitude_over_a_cycle() -> None:
    rng = np.random.default_rng(3)
    J = rng.normal(size=(2, 50)) + 1j * rng.normal(size=(2, 50))
    t = np.linspace(0, 2 * np.pi, 3601)
    sampled = np.max(np.hypot(*(np.real(J[..., None] * np.exp(1j * t)))), axis=-1)
    assert np.allclose(semi_major(J), sampled, rtol=1e-6)


def test_fields_at_several_depths_equal_single_depth_solves() -> None:
    grid = SpectralGrid(n=128, dx=50e3)
    jx, jy = u_current_spectrum(grid, I0, L)
    depths = [0.0, 15e3, 20e3, 45e3, 120e3]
    for z, multi in zip(depths, sheet_fields_at_depths(grid, jx, jy, H, T, PV98, depths), strict=True):
        single = solve_sheet(grid, jx, jy, H, T, PV98, depth=z)
        assert np.array_equal(multi.e_hat, single.e_hat) and np.array_equal(multi.b_hat, single.b_hat)
        assert multi.sigma == single.sigma


@pytest.mark.parametrize("layers", [[(100.0, float("inf"))], PV98])
def test_no_net_current_crosses_the_midplane_at_any_depth(layers) -> None:
    """(T2): int J_east dx over the line y = 0 is the k = 0 cell's share alone,
    which shrinks as 1/period."""
    shares = []
    for n in (512, 1024):
        grid = SpectralGrid(n=n, dx=20e3)
        jx, jy = u_current_spectrum(grid, I0, L)
        delta = effective_skin_depth(layers, T)
        for sol in sheet_fields_at_depths(grid, jx, jy, H, T, layers, [0.0, 0.5 * delta, delta, 2 * delta]):
            net, total = net_current_across_midplane(sol)
            assert abs(net - k0_midplane_current(sol)) < 1e-10 * total
            for east in (300e3, 700e3):  # any plane across the electrojet, inside or beyond it
                net_e, total_e = net_current_across_midplane(sol, east)
                assert abs(net_e - k0_midplane_current(sol)) < 1e-10 * total_e
            if sol.depth == 0.0:
                shares.append(abs(k0_midplane_current(sol)) / total)
    assert np.isclose(shares[1] / shares[0], 0.5, rtol=0.05)


def test_point_profiles_equal_the_full_solution() -> None:
    from electrojet_cim.depth import current_profiles

    grid = SpectralGrid(n=128, dx=50e3)
    jx, jy = u_current_spectrum(grid, I0, L)
    x, y = np.array([0.0, 0.0, 800e3, 130e3]), np.array([0.0, 500e3, 0.0, -270e3])
    depths = [0.0, 25e3, 60e3]
    prof = current_profiles(grid, jx, jy, H, T, PV98, depths, x, y)
    for i, sol in enumerate(sheet_fields_at_depths(grid, jx, jy, H, T, PV98, depths)):
        E = sol.at_points(x, y, which="E")
        assert np.allclose(prof[i], sol.sigma * E, rtol=1e-10, atol=1e-12 * np.abs(sol.sigma * E).max())


def test_current_below_a_depth_is_the_integral_of_the_current_density() -> None:
    """psi of the current below z: equals psi_K at z = 0, and the difference
    between two depths equals int psi_J dz over the layer between them."""
    grid = SpectralGrid(n=128, dx=50e3)
    jx, jy = u_current_spectrum(grid, I0, L)
    rho = 100.0
    delta = skin_depth(rho, T)
    z1, z2 = 0.4 * delta, 1.3 * delta
    below = current_below(grid, jx, jy, H, T, rho, [0.0, z1, z2])
    sol = solve_sheet(grid, jx, jy, H, T, [(rho, float("inf"))], depth=0.0)
    psi_K = sol.stream_function_on_grid("K")[2]
    assert np.abs(below[0] - psi_K).max() <= 1e-12 * np.abs(psi_K).max()
    z = np.linspace(z1, z2, 401)
    psi_J = np.array([s.stream_function_on_grid("J")[2]
                      for s in sheet_fields_at_depths(grid, jx, jy, H, T, [(rho, float("inf"))], z)])
    layer = np.trapezoid(psi_J, z, axis=0)
    assert np.abs((below[1] - below[2]) - layer).max() <= 1e-5 * np.abs(layer).max()
