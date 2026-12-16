"""Physics checks beyond the handoff's minimum acceptance criteria.

Each test compares the closed-form two-layer solution against an
*independent* statement of the same physics (Ampere's law at every depth, the
textbook impedance recursion, the uniform half-space closed form), so a
mistranslated formula cannot pass by agreeing with itself.
"""
from __future__ import annotations

import numpy as np
import pytest

from electrojet_cim.geometry import surface_impedance
from return_current.cases import CASE_A, CASE_B, CASE_C, EarthCase, all_cases, get_case
from return_current.currents import (
    ampere_cumulative_current,
    cumulative_integral,
    current_density,
    layer_current_breakdown,
    layered_depth_grid,
    total_current_finite,
    total_current_infinite,
    total_current_summary,
)
from return_current.earth_model import layer_params, two_layer_fields


def _random_params(rng: np.random.Generator, n: int):
    """Log-uniform draws over a wide, physically motivated range:
    rho 0.1 ohm-m (sea water) to 1e5 ohm-m (resistive crust), d from 0 to
    1000 km, T from 1 s to ~1 day."""
    for _ in range(n):
        rho1 = 10 ** rng.uniform(-1, 5)
        rho2 = 10 ** rng.uniform(-1, 5)
        d = 0.0 if rng.random() < 0.05 else 10 ** rng.uniform(0, 6)
        T = 10 ** rng.uniform(0, 5)
        yield rho1, rho2, d, T


# ----------------------------------------------------------------- invariance
def test_invariance_holds_over_wide_parameter_sweep() -> None:
    """Criterion 1, broadened: I_total == H0 for 500 random earths."""
    rng = np.random.default_rng(20260708)
    worst = 0.0
    for rho1, rho2, d, T in _random_params(rng, 500):
        I_total = total_current_infinite(rho1, rho2, d, T)
        assert np.isfinite(I_total), (rho1, rho2, d, T)
        worst = max(worst, abs(I_total - 1.0))
    assert worst < 1e-8, worst


@pytest.mark.parametrize(
    "rho1,rho2,d,T",
    [
        (0.25, 1000.0, 300e3, 1.0),  # d / skin depth ~ 1200: the prototype returned nan here
        (1.0, 100.0, 1.2e6, 10.0),  # d / skin depth ~ 750
        (0.1, 1e5, 1e6, 1.0),  # d / skin depth ~ 6300
    ],
)
def test_no_overflow_for_thick_conductive_top_layer(rho1, rho2, d, T) -> None:
    fields = two_layer_fields(rho1, rho2, d, T)
    z = np.array([0.0, d / 2, d])
    assert np.all(np.isfinite(fields.E1(z)))
    assert np.all(np.isfinite(fields.H1(z)))
    assert abs(total_current_infinite(rho1, rho2, d, T) - 1.0) < 1e-12
    assert np.isfinite(total_current_finite(rho1, rho2, d, T, d / 2))


def test_complex_reference_field_is_linear() -> None:
    """With H0 = 2 exp(i 30 deg), I_total == H0 and the uniform-earth surface
    phase is 45 deg relative to H0."""
    H0 = 2.0 * np.exp(1j * np.radians(30.0))
    for case in all_cases():
        assert abs(total_current_infinite(case.rho1, case.rho2, case.d, 300.0, H0=H0) - H0) < 1e-12
    fields = two_layer_fields(50.0, 50.0, 5e3, 600.0, H0=H0)
    assert abs(np.degrees(np.angle(fields.E1(0.0) / H0)) - 45.0) < 1e-9


# ------------------------------------------------- Ampere's law at every depth
def test_finite_total_equals_H0_minus_H_at_every_depth() -> None:
    """total_current_finite(zmax) == H0 - H(zmax) for zmax in either layer."""
    rng = np.random.default_rng(7)
    for rho1, rho2, d, T in _random_params(rng, 200):
        fields = two_layer_fields(rho1, rho2, d, T)
        scale = max(d, fields.skin_depth1, fields.skin_depth2)
        for zmax in rng.uniform(0, 3 * scale, 4):
            expected = 1.0 - complex(fields.H(np.array([zmax]))[0])
            got = total_current_finite(rho1, rho2, d, T, zmax)
            assert abs(got - expected) < 1e-10, (rho1, rho2, d, T, zmax)


def test_fields_continuous_at_interface_and_impedances_consistent() -> None:
    for case in all_cases():
        f = two_layer_fields(case.rho1, case.rho2, case.d, 300.0)
        assert abs(f.E1(case.d) - f.E2(case.d)) < 1e-15
        assert abs(f.H1(case.d) - f.H2(case.d)) < 1e-15
        z2 = case.d + np.array([1.0, 1e3, 5e4])
        np.testing.assert_allclose(f.E2(z2) / f.H2(z2), f.Z2, rtol=1e-12)
        # Surface impedance against the textbook recursion (Wait 1981), coded
        # independently in electrojet_cim.geometry.
        Z_surface = f.E1(0.0) / f.H0
        Z_recursion = surface_impedance([(case.rho1, case.d), (case.rho2, np.inf)], 300.0)
        np.testing.assert_allclose(Z_surface, Z_recursion, rtol=1e-12)


def test_layer_breakdown_sums_to_total() -> None:
    for case in all_cases():
        I1, I2 = layer_current_breakdown(case.rho1, case.rho2, case.d, 3600.0)
        assert abs(I1 + I2 - total_current_infinite(case.rho1, case.rho2, case.d, 3600.0)) < 1e-15
        assert abs(total_current_finite(case.rho1, case.rho2, case.d, 3600.0, case.d) - I1) < 1e-12


# ------------------------------------------- uniform half-space, fully analytic
@pytest.mark.parametrize("rho,T", [(100.0, 300.0), (100.0, 3600.0), (3.0, 60.0)])
def test_uniform_running_integral_closed_form(rho, T) -> None:
    """For a uniform earth, int_0^z J dz' = H0 (1 - exp(-k z)) with
    k = (1 + i)/delta, i.e. Re = 1 - e^{-z/delta} cos(z/delta) and
    Im = e^{-z/delta} sin(z/delta). Re peaks at z = 3 pi delta / 4 with value
    1 + e^{-3 pi/4} / sqrt(2) ~ 1.067; Im changes sign at z = pi delta."""
    fields = two_layer_fields(rho, rho, 1e4, T)
    delta = layer_params(rho, T)[3]
    u = np.linspace(0.0, 8.0, 801)
    cum = ampere_cumulative_current(fields, u * delta)
    np.testing.assert_allclose(cum.real, 1 - np.exp(-u) * np.cos(u), atol=1e-12)
    np.testing.assert_allclose(cum.imag, np.exp(-u) * np.sin(u), atol=1e-12)
    peak = np.argmax(cum.real)
    assert abs(u[peak] - 3 * np.pi / 4) < 0.011
    assert abs(cum.real[peak] - (1 + np.exp(-3 * np.pi / 4) / np.sqrt(2))) < 1e-4
    crossing = np.flatnonzero(np.diff(np.sign(cum.imag[1:])) != 0)[0] + 1
    assert abs(u[crossing] - np.pi) < 0.011


# ------------------------------------ current centroid = CIM image depth p
@pytest.mark.parametrize("case", [CASE_A, CASE_B, CASE_C], ids=lambda c: c.name)
def test_current_centroid_depth_equals_cim_image_depth(case: EarthCase) -> None:
    """int z J dz / int J dz = Z / (i omega mu0) = p for any 1-D layering:
    by parts int z J dz = int H dz, and Faraday (dE/dz = -i omega mu0 H) gives
    int H dz = E(0) / (i omega mu0). The current-weighted mean depth of the
    induced current is exactly the complex image depth of the CIM."""
    T = 300.0
    fields = two_layer_fields(case.rho1, case.rho2, case.d, T)
    deepest = 40 * max(fields.skin_depth1, fields.skin_depth2, case.d)
    z, in1 = layered_depth_grid(case.d, deepest, n=400_000)
    J = current_density(fields, case.rho1, case.rho2, case.d, z, in1)
    centroid = cumulative_integral(z, z * J)[-1] / cumulative_integral(z, J)[-1]
    p = fields.E1(0.0) / fields.H0 / (1j * fields.omega * 4e-7 * np.pi)
    assert abs(centroid - p) / abs(p) < 1e-4


# ----------------------------------- trapezoidal curves vs exact (criterion 5)
TRAPEZOID_TOLERANCE = 2e-4  # absolute, in units of H0 = 1 A/m


@pytest.mark.parametrize("T", [300.0, 3600.0])
@pytest.mark.parametrize("case", [CASE_A, CASE_B, CASE_C], ids=lambda c: c.name)
def test_trapezoid_curve_matches_exact_running_integral(case: EarthCase, T: float) -> None:
    """The plotted cumulative Re/Im curves (trapezoid, 8000 points, interface
    resolved) agree with the exact Ampere running integral at every depth,
    and their endpoints with total_current_finite, to TRAPEZOID_TOLERANCE."""
    zmax = 300e3
    fields = two_layer_fields(case.rho1, case.rho2, case.d, T)
    z, in1 = layered_depth_grid(case.d, zmax, n=8000)
    J = current_density(fields, case.rho1, case.rho2, case.d, z, in1)
    cum_re = cumulative_integral(z, J.real)
    cum_im = cumulative_integral(z, J.imag)
    exact = ampere_cumulative_current(fields, z, in1)
    assert np.max(np.abs(cum_re - exact.real)) < TRAPEZOID_TOLERANCE
    assert np.max(np.abs(cum_im - exact.imag)) < TRAPEZOID_TOLERANCE
    total = total_current_finite(case.rho1, case.rho2, case.d, T, zmax)
    assert abs(cum_re[-1] - total.real) < TRAPEZOID_TOLERANCE
    assert abs(cum_im[-1] - total.imag) < TRAPEZOID_TOLERANCE


# ------------------------------------------------------------- depth grids
def test_layered_depth_grid_duplicates_interface() -> None:
    z, in1 = layered_depth_grid(10e3, 300e3, n=1000)
    assert z.size == 1000 and in1.size == 1000
    assert np.all(np.diff(z) >= 0)
    assert z[0] == 0.0 and z[-1] == 300e3
    interface = np.flatnonzero(z == 10e3)
    assert interface.size == 2
    assert in1[interface[0]] and not in1[interface[1]]
    assert in1.sum() >= 200


def test_layered_depth_grid_single_layer_cases() -> None:
    z, in1 = layered_depth_grid(500e3, 300e3, n=100)
    assert in1.all() and np.unique(z).size == 100
    z, in1 = layered_depth_grid(0.0, 300e3, n=100)
    assert not in1.any()


# ------------------------------------------------------------ input checking
def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        two_layer_fields(-1.0, 10.0, 1e3, 300.0)
    with pytest.raises(ValueError):
        two_layer_fields(1.0, 10.0, -1.0, 300.0)
    with pytest.raises(ValueError):
        two_layer_fields(1.0, 10.0, 1e3, 0.0)
    with pytest.raises(ValueError):
        total_current_finite(1.0, 10.0, 1e3, 300.0, -5.0)
    with pytest.raises(ValueError):
        EarthCase("X", "bad", rho1=0.0, rho2=1.0, d=1.0)
    fields = two_layer_fields(10.0, 3000.0, 10e3, 300.0)
    with pytest.raises(ValueError):
        current_density(fields, 3000.0, 10.0, 100e3, np.array([0.0]))  # wrong case's parameters
    assert total_current_finite(1.0, 10.0, 1e3, 300.0, 0.0) == 0


def test_case_lookup() -> None:
    assert get_case("a") is CASE_A
    assert get_case(" B ") is CASE_B
    with pytest.raises(KeyError):
        get_case("D")
    assert "\n" in CASE_A.legend_label and CASE_A.legend_label.startswith("A:")


# ------------------------------------------------- capture summary / zmax note
def test_capture_summary_reports_complex_error_not_just_magnitude() -> None:
    """|I_fin|/|I_inf| hides phase error. At T = 300 s, zmax = 300 km, Case A
    captures 99.0 % in magnitude but the domain is only 0.63 substratum skin
    depths (477 km) deep, so the complex error is 5.6 % (phase +3.2 deg).
    Only Case B converges to 2 %; at T = 3600 s none does (skin depths grow
    as sqrt(T)). Regression values from the closed form, 2026-12."""
    short = {r.case: r for r in total_current_summary(all_cases(), 300.0, 300e3)}
    long = total_current_summary(all_cases(), 3600.0, 300e3)
    expected = {"A": (99.03, 3.19, 0.0563), "B": (99.96, 0.03, 0.0007), "C": (103.06, -0.53, 0.0320)}
    for name, (capture, phase, rel_err) in expected.items():
        assert short[name].fraction_captured == pytest.approx(capture, abs=0.01)
        assert short[name].finite_phase_deg == pytest.approx(phase, abs=0.01)
        assert short[name].relative_error == pytest.approx(rel_err, abs=1e-4)
    assert [r.case for r in short.values() if r.converged] == ["B"]
    assert not any(r.converged for r in long)
    for r in list(short.values()) + long:
        assert r.relative_error == pytest.approx(abs(r.finite_current - r.infinite_current), abs=1e-12)
