from __future__ import annotations

import numpy as np
import pytest

from return_current.cases import CASE_A, CASE_B, CASE_C
from return_current.currents import cumulative_integral, current_density, total_current_finite, total_current_infinite
from return_current.earth_model import two_layer_fields, layer_params


def test_exact_invariance_randomized() -> None:
    rng = np.random.default_rng(1234)
    print("\n[test_exact_invariance_randomized]")
    for i in range(5):
        rho1 = 10 ** rng.uniform(0, 4)
        rho2 = 10 ** rng.uniform(0, 4)
        d = 10 ** rng.uniform(2, 6)
        T = 10 ** rng.uniform(1, 4)
        I_total = total_current_infinite(rho1, rho2, d, T)
        err = abs(I_total - 1.0)
        print(f"  draw {i}: rho1={rho1:.4g} rho2={rho2:.4g} d={d:.4g} T={T:.4g} "
              f"-> I_total={I_total:.10f}  |I_total-1|={err:.2e}")
        assert err < 1e-8


def test_finite_current_converges_better_for_larger_depth() -> None:
    rho1, rho2, d, T = CASE_A.rho1, CASE_A.rho2, CASE_A.d, 300.0
    _, _, _, skin_depth = layer_params(rho1, T)
    I_inf = total_current_infinite(rho1, rho2, d, T)
    I_1sd = total_current_finite(rho1, rho2, d, T, skin_depth)
    I_10sd = total_current_finite(rho1, rho2, d, T, 10 * skin_depth)
    err_1 = abs(I_1sd - I_inf)
    err_10 = abs(I_10sd - I_inf)
    print("\n[test_finite_current_converges_better_for_larger_depth]")
    print(f"  skin_depth={skin_depth:.2f} m, I_inf={I_inf:.6f}")
    print(f"  zmax=1xskin : I_finite={I_1sd:.6f}  err={err_1:.4e}")
    print(f"  zmax=10xskin: I_finite={I_10sd:.6f}  err={err_10:.4e}")
    assert err_10 < err_1


def test_cumulative_endpoint_matches_finite_total() -> None:
    case = CASE_B
    T = 300.0
    zmax = 300_000.0
    z = np.linspace(0.0, zmax, 10_000)
    fields = two_layer_fields(case.rho1, case.rho2, case.d, T)
    J = current_density(fields, case.rho1, case.rho2, case.d, z)
    cum_re = cumulative_integral(z, np.real(J))
    cum_im = cumulative_integral(z, np.imag(J))
    total = total_current_finite(case.rho1, case.rho2, case.d, T, zmax)
    print("\n[test_cumulative_endpoint_matches_finite_total]")
    print(f"  case={case.name}  closed-form total_current_finite = {total:.6f}")
    print(f"  numerical cumulative endpoint: Re={cum_re[-1]:.6f}  Im={cum_im[-1]:.6f}")
    print(f"  closed-form:                  Re={np.real(total):.6f}  Im={np.imag(total):.6f}")
    np.testing.assert_allclose(cum_re[-1], np.real(total), rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(cum_im[-1], np.imag(total), rtol=5e-3, atol=5e-3)


def test_regression_capture_values_at_300s() -> None:
    cases = [CASE_A, CASE_B, CASE_C]
    expected = {"A": 99.0, "B": 100.0, "C": 103.1}
    print("\n[test_regression_capture_values_at_300s]")
    for case in cases:
        I_fin = total_current_finite(case.rho1, case.rho2, case.d, 300.0, 300_000.0)
        I_inf = total_current_infinite(case.rho1, case.rho2, case.d, 300.0)
        capture = abs(I_fin) / abs(I_inf) * 100.0
        diff = abs(capture - expected[case.name])
        print(f"  Case {case.name}: capture={capture:.2f}%  expected~{expected[case.name]}%  diff={diff:.3f}")
        assert diff < 1.0


# --- Test 1: exact invariance (Ampere's law) -------------------------------
@pytest.mark.parametrize("rho1,rho2,d,T", [
    (10.0,   3000.0, 10_000.0,  300.0),    # Case A
    (3000.0, 10.0,   100_000.0, 300.0),    # Case B
    (100.0,  100.0,  10_000.0,  300.0),    # Case C (uniform)
    (5.0,    5.0,    1_234.0,   3600.0),   # arbitrary uniform, different T
    (1.0,    50_000.0, 500.0,   60.0),     # arbitrary, extreme contrast
])
def test_total_current_infinite_equals_H0(rho1, rho2, d, T):
    """The depth-integrated total current must equal H0 exactly (to near
    machine precision), independent of rho1, rho2, d, and T. This is an
    Ampere's-law result (H(0) - H(inf) = H0), not an approximation -- if
    this test fails by more than ~1e-8, something in the two-layer field
    derivation was mistranslated."""
    H0 = 1.0 + 0j
    I_total = total_current_infinite(rho1, rho2, d, T, H0=H0)
    err = abs(I_total - H0)
    print(f"\n[test_total_current_infinite_equals_H0] rho1={rho1} rho2={rho2} d={d} T={T} "
          f"-> I_total={I_total:.10f}  |I_total-H0|={err:.2e}")
    assert err < 1e-8


# --- Test 2: exact 45 degree surface phase for the uniform case -----------
@pytest.mark.parametrize("rho,T,d", [
    (100.0, 300.0,  10_000.0),
    (5.0,   3600.0, 1_234.0),
    (1.0,   60.0,   1.0),
])
def test_uniform_case_surface_phase_is_45_degrees(rho, T, d):
    """For rho1 == rho2 (a uniform half-space), the surface impedance
    Z = sqrt(i*omega*mu0*rho) has phase exactly 45 degrees for ANY
    frequency or layer thickness, since sqrt(i) = e^(i*pi/4). Since J=sigma*E
    and sigma is real, E(0) and J(0) must also have phase exactly 45
    degrees. This is an exact algebraic identity, not a fit -- the tolerance
    here (1e-6 deg) is floating-point slack, not physical uncertainty.

    NOTE: evaluate at z=0.0 exactly, not a small-epsilon offset. E(z) has
    no singularity at z=0, so there is no need for an epsilon here (unlike
    in the plotting code, where a tiny offset is used only to keep
    np.unwrap well-defined across a depth *array*). Using a nonzero
    epsilon here introduces a spurious z-dependent phase error that grows
    as skin depth shrinks (i.e. at short periods / low resistivity) and
    can make this test flake for no physical reason.
    """
    fields = two_layer_fields(rho, rho, d, T, H0=1.0 + 0j)
    surface_phase_deg = np.degrees(np.angle(fields.E1(0.0)))
    diff = abs(surface_phase_deg - 45.0)
    print(f"\n[test_uniform_case_surface_phase_is_45_degrees] rho={rho} T={T} d={d} "
          f"-> phase={surface_phase_deg:.10f} deg  |phase-45|={diff:.2e}")
    assert diff < 1e-6


# --- Test 3: layer-by-layer breakdown must be non-trivial and match reference
# values -- guards against a stub that hardcodes I_total = H0 without doing
# any real computation. A function that ignores rho1/rho2/d/T cannot produce
# these specific (non-round) numbers by coincidence.
@pytest.mark.parametrize("rho1,rho2,d,T,expected_I1,expected_I2", [
    (10.0,   3000.0, 10_000.0,  300.0, 0.925304 + 0.071342j, 0.074696 - 0.071342j),  # Case A
    (3000.0, 10.0,   100_000.0, 300.0, 0.014495 + 0.054684j, 0.985505 - 0.054684j),  # Case B
    (100.0,  100.0,  10_000.0,  300.0, 0.114240 + 0.102058j, 0.885760 - 0.102058j),  # Case C
])
def test_layer_breakdown_matches_reference(rho1, rho2, d, T, expected_I1, expected_I2):
    """I1 (layer-1 contribution) and I2 (layer-2 contribution) individually
    must match these reference values (computed independently from the
    validated prototype during the 2026-07 return-current session), not just
    their sum. This is the test that actually exercises the physics --
    total_current_infinite() alone can be satisfied by a stub that just
    returns H0; this test cannot."""
    from return_current.currents import layer_current_breakdown  # expects (I1, I2) tuple;
    # if this function doesn't exist yet, that itself is a sign
    # total_current_infinite was implemented as a shortcut rather than by
    # summing real per-layer contributions -- ask Codex to expose it.
    I1, I2 = layer_current_breakdown(rho1, rho2, d, T, H0=1.0 + 0j)
    err1 = abs(I1 - expected_I1)
    err2 = abs(I2 - expected_I2)
    errsum = abs((I1 + I2) - 1.0)
    print(f"\n[test_layer_breakdown_matches_reference] rho1={rho1} rho2={rho2} d={d} T={T}")
    print(f"  I1={I1:.6f}  expected={expected_I1:.6f}  err={err1:.2e}")
    print(f"  I2={I2:.6f}  expected={expected_I2:.6f}  err={err2:.2e}")
    print(f"  I1+I2={I1+I2:.6f}  |I1+I2-1|={errsum:.2e}")
    assert err1 < 1e-5
    assert err2 < 1e-5
    assert errsum < 1e-8
