"""Validation of the finite-electrojet fields against independent references.

Reference chain (each link uses code the next one does not):

1. Fukushima (1976) in free space: the true U-current (vertical field-aligned
   currents + line, finite-wire Biot-Savart) equals the horizontal equivalent
   system (line + radial currents, closed forms) everywhere below the ionosphere.
2. The 2-D Fourier source spectrum reproduces those closed forms (insulating earth).
3. The real-space complex-image code equals the Fourier solution with the
   image kernel C(k) = tanh(kp)/k, so the complex image itself is implemented right.
4. The CIM approximation is then measured against the exact layered-earth
   solution (full C(k)) for Pirjola & Viljanen's (1998) test case and others.
"""
from __future__ import annotations

import numpy as np
import pytest

from electrojet_cim.cim import (
    cim_surface_fields,
    equivalent_system_free_space,
    infinite_line_cim_surface_fields,
)
from electrojet_cim.fields import (
    field_from_exact_U_current,
    field_from_U_current,
    image_return_current_across_midplane,
    return_current_across_midplane,
    u_current_solution,
)
from electrojet_cim.fukushima import StraightCurrentSegment, segment_bfield, u_current_bfield_free_space
from electrojet_cim.geometry import MU0, image_depth_horizontal, surface_impedance
from electrojet_cim.spectral import (
    SpectralGrid,
    _depth_integral,
    _layer_tables,
    _transfer,
    c_response,
    solve_sheet,
    u_current_spectrum,
)
from return_current.earth_model import two_layer_fields

I0, L, H, T = 1.0e6, 1.0e6, 110.0e3, 300.0
OMEGA = 2.0 * np.pi / T
PV98 = [(100.0, 20e3), (2000.0, 30e3), (50.0, np.inf)]
EARTHS = {
    "PV98 three-layer": PV98,
    "uniform 100 ohm-m": [(100.0, np.inf)],
    "Case B (3000 over 10 ohm-m)": [(3000.0, 100e3), (10.0, np.inf)],
}
GRID = SpectralGrid(n=1024, dx=20e3)
X_PROFILE = np.linspace(-1000e3, 1000e3, 81)
PROFILES_Y = (100e3, 500e3)  # PV98: near the centre and at the east end
# PV98 report CIM and exact results agreeing to within the line width of their
# Figs. 3-4; we require the largest deviation along each profile to stay below
# 3 % of the largest field value on that profile (observed: 1.1-1.6 %).
CIM_TOLERANCE = 0.03


def p_of(layers, period=T):
    return image_depth_horizontal(surface_impedance(layers, period), period)


def rel_err(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def cim_vs_exact(layers, period=T, p_override=None):
    p = p_of(layers, period) if p_override is None else p_override
    sol = u_current_solution(I0, L, H, period, layers, grid=GRID)
    worst_b = worst_e = 0.0
    for y in PROFILES_Y:
        b_cim, e_cim = cim_surface_fields(I0, L, H, p, 2.0 * np.pi / period, X_PROFILE, y)
        b_ex, e_ex = sol.at_points(X_PROFILE, y)
        worst_b = max(worst_b, rel_err(b_cim, b_ex))
        worst_e = max(worst_e, rel_err(e_cim, e_ex))
    return worst_b, worst_e


# --- 1. Fukushima's theorem and the Biot-Savart building block -------------------------


def test_segment_bfield_matches_infinite_wire() -> None:
    seg = StraightCurrentSegment(np.array([0.0, -1e9, -H]), np.array([0.0, 1e9, -H]), I0)
    b = segment_bfield(seg, 0.0, 0.0, 0.0)
    # Eastward current overhead -> northward field below (x north, y east, z down).
    np.testing.assert_allclose(b, [MU0 * I0 / (2 * np.pi * H), 0.0, 0.0], rtol=1e-7, atol=1e-18)  # finite length: (h/half-length)^2/2 ~ 6e-9


def test_fukushima_theorem_in_free_space() -> None:
    rng = np.random.default_rng(7)
    x = rng.uniform(-2000e3, 2000e3, 300)
    y = rng.uniform(-2000e3, 2000e3, 300)
    z = rng.uniform(-0.9 * H, 100e3, 300)  # anywhere below the ionospheric plane
    true_u = u_current_bfield_free_space(I0, L, H, x, y, z)
    equivalent = equivalent_system_free_space(I0, L, H, x, y, z)
    assert rel_err(equivalent, true_u) < 1e-6


# --- 2-3. Spectral source and the complex-image implementation -------------------------


def test_spectral_source_matches_closed_forms_in_free_space() -> None:
    jx, jy = u_current_spectrum(GRID, I0, L)
    free = solve_sheet(GRID, jx, jy, H, T, kernel="free")
    for y in PROFILES_Y:
        b_spec = free.at_points(X_PROFILE, y, which="B")
        b_closed = equivalent_system_free_space(I0, L, H, X_PROFILE, y, np.zeros_like(X_PROFILE))
        assert rel_err(b_spec, b_closed) < 1e-4


@pytest.mark.parametrize("name", sorted(EARTHS))
def test_real_space_cim_equals_fourier_image_kernel(name: str) -> None:
    p = p_of(EARTHS[name])
    jx, jy = u_current_spectrum(GRID, I0, L)
    kernel = solve_sheet(GRID, jx, jy, H, T, kernel="cim", p=p)
    for y in PROFILES_Y:
        b_k, e_k = kernel.at_points(X_PROFILE, y)
        b_c, e_c = cim_surface_fields(I0, L, H, p, OMEGA, X_PROFILE, y)
        assert rel_err(b_c, b_k) < 1e-4
        assert rel_err(e_c, e_k) < 1e-4


# --- Layered-earth response ------------------------------------------------------------


def test_pv98_image_depth() -> None:
    p = p_of(PV98)
    assert abs(p.real / 1e3 - 57.0) < 0.5 and abs(p.imag / 1e3 + 42.0) < 0.5  # PV98: p = (57 - 42i) km


@pytest.mark.parametrize("name", sorted(EARTHS))
def test_c_response_at_zero_wavenumber_is_plane_wave_p(name: str) -> None:
    np.testing.assert_allclose(c_response(np.array([0.0]), EARTHS[name], T)[0], p_of(EARTHS[name]), rtol=1e-12)


def test_c_response_tends_to_one_over_k_at_short_wavelength() -> None:
    k = np.array([1e-2])  # 1/k = 100 m, far below every skin depth
    np.testing.assert_allclose(c_response(k, PV98, T), 1.0 / k, rtol=1e-3)


@pytest.mark.parametrize("rho1,rho2,d", [(10.0, 3000.0, 10e3), (3000.0, 10.0, 100e3)])
def test_depth_transfer_at_k0_matches_stage1_two_layer_model(rho1, rho2, d) -> None:
    layers = [(rho1, d), (rho2, np.inf)]
    tab = _layer_tables(np.array([0.0]), layers, OMEGA)
    fields = two_layer_fields(rho1, rho2, d, T)
    for z in (0.0, 0.3 * d, 0.99 * d, 1.5 * d, 4 * d):
        j = 0 if z < d else 1
        t, _ = _transfer(tab, j, z)
        expected = fields.E(np.array([z]), np.array([z < d]))[0] / fields.E(np.array([0.0]), np.array([True]))[0]
        np.testing.assert_allclose(t[0], expected, rtol=1e-10)


@pytest.mark.parametrize("name", sorted(EARTHS))
def test_depth_integrated_current_obeys_ampere_at_k0(name: str) -> None:
    """Plane wave: integral sigma E dz = H0 and E(0) = Z H0, so the integral of t is 1/Z."""
    layers = EARTHS[name]
    tab = _layer_tables(np.array([0.0]), layers, OMEGA)
    np.testing.assert_allclose(_depth_integral(tab)[0], 1.0 / surface_impedance(layers, T), rtol=1e-10)


# --- 4. CIM against the exact layered-earth solution -----------------------------------


@pytest.mark.parametrize("name", sorted(EARTHS))
def test_cim_matches_exact_u_current(name: str) -> None:
    worst_b, worst_e = cim_vs_exact(EARTHS[name])
    assert worst_b < CIM_TOLERANCE, f"B deviates by {worst_b:.2%}"
    assert worst_e < CIM_TOLERANCE, f"E deviates by {worst_e:.2%}"


def test_public_functions_agree_with_the_engines() -> None:
    x = np.array([-300e3, 0.0, 250e3])
    b_c, e_c = field_from_U_current(I0, L, H, T, PV98, x, 100e3)
    b_x, e_x = field_from_exact_U_current(I0, L, H, T, PV98, x, 100e3, 0.0)
    assert rel_err(b_c, b_x) < CIM_TOLERANCE and rel_err(e_c, e_x) < CIM_TOLERANCE


@pytest.mark.parametrize(
    "label,p_factory",
    [
        ("real part of p only", lambda p: complex(p.real, 0.0)),
        ("perfect conductor (p = 0)", lambda p: 0.0j),
        ("image at h + p instead of h + 2p", lambda p: 0.5 * p),
    ],
)
def test_broken_cim_is_detected(label: str, p_factory) -> None:
    """The comparison is not vacuous: plausible mistakes in the image fail it."""
    p_bad = p_factory(p_of(PV98))
    worst_b, worst_e = cim_vs_exact(PV98, p_override=p_bad)
    assert max(worst_b, worst_e) > 2 * CIM_TOLERANCE, label


def test_cim_degrades_for_conductive_over_resistive_earth() -> None:
    """Documented limitation: a thin conductor over a resistor makes C(k) depend strongly on k.

    Case A (10 ohm-m, 10 km over 3000 ohm-m) at T = 3600 s: CIM errors of ~15-19 %.
    """
    worst_b, worst_e = cim_vs_exact([(10.0, 10e3), (3000.0, np.inf)], period=3600.0)
    assert worst_b > 0.10 and worst_e > 0.10


def test_long_electrojet_tends_to_infinite_line_cim() -> None:
    """L -> infinity: the end (field-aligned current) contributions fall off as 1/L."""
    p = p_of(PV98)
    x = np.linspace(-1000e3, 1000e3, 41)
    b_inf, e_inf = infinite_line_cim_surface_fields(I0, H, p, OMEGA, x)
    errs = []
    for length in (1e7, 4e7):
        b, e = cim_surface_fields(I0, length, H, p, OMEGA, x, 0.0)
        errs.append(max(rel_err(b, b_inf), rel_err(e, e_inf)))
    assert errs[1] < 0.01
    assert 3.0 < errs[0] / errs[1] < 5.0


@pytest.mark.skip(
    reason="Needs Boteler & Pirjola (1998, GJI 132, 31-40) to compare the infinite-line CIM with "
    "their published numbers; the L -> infinity limit itself is tested above."
)
def test_infinite_line_against_boteler_pirjola_1998() -> None:
    raise AssertionError("placeholder")


# --- Ground current pattern (handoff criterion 8.3) ------------------------------------


def test_ground_current_is_horizontal_and_divergence_free() -> None:
    sol = u_current_solution(I0, L, H, T, PV98, depth=10e3, grid=GRID)
    X, Y, _, E = sol.on_grid()
    J = sol.sigma * E
    dx = GRID.dx
    djx = np.gradient(J[0], dx, axis=1)
    djy = np.gradient(J[1], dx, axis=0)
    div = djx + djy
    scale = np.max(np.abs(djx)) + np.max(np.abs(djy))
    assert np.max(np.abs(div)) / scale < 0.02
    assert J.shape[0] == 2  # TE mode: no vertical current in a layered earth


def test_return_current_closes_in_loops() -> None:
    """Under the midpoint the earth current flows back (negative) but the net through the
    whole plane y = 0 tends to zero, following the image sheet at large distance."""
    sol = u_current_solution(I0, L, H, T, PV98, grid=GRID)
    widths = np.array([250e3, 3000e3])
    exact = return_current_across_midplane(sol, widths) / I0
    image = image_return_current_across_midplane(I0, L, widths) / I0
    assert -0.5 < exact[0].real < -0.3  # 30-50 % of I0 returns within 250 km
    assert abs(exact[1].real - image[1].real) < 0.01
    assert abs(exact[1].real) < 0.15
