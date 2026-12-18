"""Thin-sheet model (electrojet_cim.thin_sheet) and real-bathymetry helpers (electrojet_cim.bathymetry)."""

import numpy as np
import pytest

from electrojet_cim.bathymetry import (
    aeqd_forward,
    aeqd_inverse,
    etopo_url,
    open_sea,
    sea_conductance_map,
)
from electrojet_cim.geometry import MU0
from electrojet_cim.spectral import (
    SpectralGrid,
    c_response,
    solve_sheet,
    stream_function_hat,
    u_current_spectrum,
)
from electrojet_cim.thin_sheet import solve_thin_sheet, tm_impedance

I0, L, H, T = 1e6, 1000e3, 110e3, 300.0
PV98 = [(100.0, 20e3), (2000.0, 30e3), (50.0, np.inf)]
GRID = SpectralGrid(n=128, dx=40e3)
OMEGA = 2 * np.pi / T


def test_tm_impedance_limits():
    k = np.array([0.0, 1e-7, 1e-5, 1e-3])
    g = np.sqrt(k**2 + 1j * OMEGA * MU0 / 100.0)
    np.testing.assert_allclose(tm_impedance(k, [(100.0, np.inf)], T), g * 100.0, rtol=1e-14)
    # k = 0: the plane wave, whose TE and TM impedances agree
    np.testing.assert_allclose(tm_impedance([0.0], PV98, T), 1j * OMEGA * MU0 * c_response([0.0], PV98, T),
                               rtol=1e-12)
    # short wavelengths see only the top layer: the static spreading resistance k rho_1
    np.testing.assert_allclose(tm_impedance([1e-2], PV98, T), 1e-2 * 100.0, rtol=1e-5)


def _uniform_sheet_E(S):
    """Closed form: a uniform sheet S in parallel with the earth below (C) and the air above."""
    kx, ky = GRID.wavenumbers()
    k = np.hypot(kx, ky)
    c = c_response(k, PV98, T)
    jx, jy = u_current_spectrum(GRID, I0, L)
    e = -1j * OMEGA * MU0 * np.exp(-k * H) * c / (1 + k * c + 1j * OMEGA * MU0 * c * S) * np.stack([jx, jy])
    return np.fft.fftshift(np.fft.ifft2(e, axes=(-2, -1)), axes=(-2, -1)) / GRID.dx**2


@pytest.mark.parametrize("S_b", [None, 1.0, 1e4])
def test_uniform_sheet_matches_closed_form(S_b):
    jx, jy = u_current_spectrum(GRID, I0, L)
    S = 2000.0
    sol = solve_thin_sheet(GRID, jx, jy, H, T, PV98, np.full((GRID.n, GRID.n), S), S_b=S_b)
    E = _uniform_sheet_E(S)
    assert np.max(np.abs(sol.E - E)) < 1e-7 * np.max(np.abs(E))
    np.testing.assert_allclose(sol.K_sheet, S * sol.E)


def test_thin_sheet_is_a_thin_water_layer():
    """A 200 m sea (S = 667 S): the same as a 200 m layer of sea water in the exact
    layered solution, to (d/delta_w)^2 for E and better for all the earth current."""
    jx, jy = u_current_spectrum(GRID, I0, L)
    sol = solve_thin_sheet(GRID, jx, jy, H, T, PV98, np.full((GRID.n, GRID.n), 200.0 / 0.3))
    ref = solve_sheet(GRID, jx, jy, H, T, [(0.3, 200.0)] + PV98)
    E_ref = ref.on_grid()[3]
    K_ref = ref.integrated_current_on_grid()[2]
    assert np.max(np.abs(sol.E - E_ref)) < 5e-3 * np.max(np.abs(E_ref))
    assert np.max(np.abs(sol.K_total - K_ref)) < 3e-3 * np.max(np.abs(K_ref))


@pytest.fixture(scope="module")
def patch():
    """A 4 km deep square sea, 600 km across, south-east of the electrojet's centre."""
    c = GRID.sorted_coords()
    north, east = np.meshgrid(c, c)  # [east, north], as the solver's arrays
    S = np.where((np.abs(north + 300e3) < 300e3) & (np.abs(east - 200e3) < 300e3), 4e3 / 0.3, 0.0)
    jx, jy = u_current_spectrum(GRID, I0, L)
    return S, [solve_thin_sheet(GRID, jx, jy, H, T, PV98, S, S_b=s) for s in (3.0, 300.0)]


def test_answer_does_not_depend_on_the_background_sheet(patch):
    _, (a, b) = patch
    assert np.max(np.abs(a.E - b.E)) < 1e-6 * np.max(np.abs(a.E))


def test_current_is_divergence_free_and_has_its_stream_function(patch):
    S, (sol, _) = patch
    assert np.all(sol.K_sheet[:, S == 0] == 0)
    kx, ky = GRID.wavenumbers()
    K_hat = np.fft.fft2(np.fft.ifftshift(sol.K_total, axes=(-2, -1)), axes=(-2, -1))
    div = kx * K_hat[0] + ky * K_hat[1]
    assert np.max(np.abs(div)) < 1e-10 * np.max(np.hypot(kx, ky) * np.abs(K_hat))
    psi_hat = stream_function_hat(GRID, *K_hat)
    back = np.stack([1j * ky * psi_hat, -1j * kx * psi_hat])
    back[:, 0, 0] = K_hat[:, 0, 0]
    np.testing.assert_allclose(np.fft.ifft2(back, axes=(-2, -1)), np.fft.ifftshift(sol.K_total, axes=(-2, -1)),
                               atol=1e-10 * np.max(np.abs(sol.K_total)))
    psi = np.fft.fftshift(np.fft.ifft2(psi_hat), axes=(-2, -1))
    np.testing.assert_allclose(sol.psi, psi, atol=1e-12 * np.max(np.abs(psi)))


def test_sea_patch_draws_current_and_leaks_it(patch):
    """The sea carries more current per metre than the land next to it, and the
    charges at its edge (the TM part) make its own current divergent: it leaks
    into the earth below, while all the earth current together does not."""
    S, (sol, _) = patch
    Kt = np.hypot(*np.abs(sol.K_total))
    sea = S > 0
    assert np.max(Kt[sea]) > 1.5 * np.max(Kt[~sea])
    kx, ky = GRID.wavenumbers()
    Ks_hat = np.fft.fft2(np.fft.ifftshift(sol.K_sheet, axes=(-2, -1)), axes=(-2, -1))
    div = np.abs(kx * Ks_hat[0] + ky * Ks_hat[1])
    assert np.max(div) > 0.1 * np.max(np.hypot(kx, ky) * np.hypot(*np.abs(Ks_hat)))


def test_current_below_a_depth(patch):
    """Just below the surface the plane holds all the earth current but the sheet's;
    deeper planes hold less, and below 2 delta* it is small."""
    _, (sol, _) = patch
    kx, ky = GRID.wavenumbers()
    K_hat = np.fft.fft2(np.fft.ifftshift(sol.K_total - sol.K_sheet, axes=(-2, -1)), axes=(-2, -1))
    ref = np.fft.fftshift(np.fft.ifft2(stream_function_hat(GRID, *K_hat)), axes=(-2, -1))
    top = sol.stream_function_below(1e-3)
    assert np.max(np.abs(top - ref)) < 1e-6 * np.max(np.abs(ref))
    peaks = [np.max(np.abs(sol.stream_function_below(d))) for d in (10e3, 60e3, 114e3, 227e3)]
    assert all(a > b for a, b in zip(peaks[:-1], peaks[1:]))
    assert peaks[-1] < 0.05 * np.max(np.abs(sol.psi))
    with pytest.raises(ValueError):
        sol.stream_function_below(0.0)


def test_bad_inputs():
    jx, jy = u_current_spectrum(GRID, I0, L)
    with pytest.raises(ValueError):
        solve_thin_sheet(GRID, jx, jy, H, T, PV98, np.zeros((4, 4)))
    with pytest.raises(ValueError):
        solve_thin_sheet(GRID, jx, jy, H, T, PV98, -np.ones((GRID.n, GRID.n)))
    with pytest.raises(ValueError):
        solve_thin_sheet(GRID, jx, jy, 0.0, T, PV98, np.zeros((GRID.n, GRID.n)))


# ----------------------------------------------------------------------------- bathymetry
def test_map_projection_round_trip_and_true_distance():
    lat0, lon0 = 40.5, -72.0
    north, east = np.meshgrid(np.linspace(-2e6, 2e6, 41), np.linspace(-2.5e6, 2.5e6, 51))
    lat, lon = aeqd_inverse(north, east, lat0, lon0)
    n2, e2 = aeqd_forward(lat, lon, lat0, lon0)
    np.testing.assert_allclose(n2, north, atol=1e-6)
    np.testing.assert_allclose(e2, east, atol=1e-6)
    # great-circle distance from the centre equals the map distance
    phi, phi0 = np.radians(lat), np.radians(lat0)
    dlam = np.radians(lon - lon0)
    hav = np.sin((phi - phi0) / 2) ** 2 + np.cos(phi) * np.cos(phi0) * np.sin(dlam / 2) ** 2
    np.testing.assert_allclose(2 * 6371e3 * np.arcsin(np.sqrt(hav)), np.hypot(north, east), atol=1e-6)
    # due north and due east of the centre
    assert np.isclose(aeqd_inverse(111.19e3, 0.0, lat0, lon0)[0], lat0 + 1.0, atol=1e-3)
    assert aeqd_inverse(0.0, 100e3, lat0, lon0)[1] > lon0


def test_open_sea_leaves_out_lakes_below_sea_level():
    relief = np.full((20, 30), 100.0)
    relief[:, 20:] = -4000.0  # ocean to the east
    relief[5:8, 3:6] = -150.0  # a lake whose bed is below sea level
    relief[10, 15:20] = -10.0  # an estuary joined to the ocean
    sea = open_sea(relief, (0, 29))
    assert sea[:, 20:].all() and sea[10, 15:20].all() and not sea[5:8, 3:6].any()
    with pytest.raises(ValueError):
        open_sea(relief, (0, 0))


def test_sea_conductance_map():
    lat = np.linspace(30.0, 50.0, 201)
    lon = np.linspace(-80.0, -60.0, 201)
    relief = np.where(lon[None, :] > -70.05, -1000.0, 50.0) * np.ones((lat.size, 1))
    n_mid, e_mid = aeqd_forward(40.0, -70.05, 40.0, -70.0)  # half-way between a land and a sea sample
    north = np.array([0.0, 0.0, n_mid, 0.0, 3e6])
    east = np.array([-300e3, 300e3, e_mid, 3e6, 300e3])
    S = sea_conductance_map(lat, lon, relief, north, east, 40.0, -70.0)
    full = 1000 / 0.3
    np.testing.assert_allclose(S, [0.0, full, 0.5 * full, full, full], rtol=1e-9, atol=1e-9)  # the last two: outside


def test_etopo_url():
    url = etopo_url((25, 55), (-95, -45))
    assert url == ("https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc"
                   "?altitude%5B(25):1:(55)%5D%5B(-95):1:(-45)%5D")
