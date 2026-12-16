from __future__ import annotations

import numpy as np

from return_current.earth_model import layer_params, two_layer_fields


def test_layer_params_structure() -> None:
    omega, k, Z, skin_depth = layer_params(100.0, 300.0)
    assert omega > 0
    assert np.iscomplexobj(k)
    assert np.iscomplexobj(Z)
    assert skin_depth > 0


def test_uniform_reduction_matches_single_half_space() -> None:
    rho = 100.0
    d = 12_345.0
    T = 300.0
    H0 = 1.0 + 0j
    fields = two_layer_fields(rho, rho, d, T, H0=H0)
    _, k, Z, _ = layer_params(rho, T)
    z = np.array([1e-3, 10.0, 10_000.0])
    expected = Z * H0 * np.exp(-k * z)
    np.testing.assert_allclose(fields.E1(z), expected)
    np.testing.assert_allclose(fields.E2(z), expected)


def test_exact_surface_phase_is_45_degrees_for_uniform_case() -> None:
    rho = 250.0
    fields = two_layer_fields(rho, rho, 50_000.0, 3600.0)
    phase = np.degrees(np.angle(fields.E1(1e-3)))
    assert abs(phase - 45.0) < 1e-6
