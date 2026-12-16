from __future__ import annotations

import numpy as np

from electrojet_cim.geometry import image_depth_horizontal, image_depth_vertical, surface_impedance
from return_current.earth_model import layer_params


def test_surface_impedance_uniform_layer_matches_stage1() -> None:
    rho = 100.0
    T = 300.0
    _, _, Z_ref, _ = layer_params(rho, T)
    Z = surface_impedance([(rho, float("inf"))], T)
    np.testing.assert_allclose(Z, Z_ref)


def test_image_depth_horizontal_matches_plane_wave_definition() -> None:
    rho = 100.0
    T = 300.0
    _, _, Z_ref, _ = layer_params(rho, T)
    p = image_depth_horizontal(Z_ref, T)
    omega = 2.0 * np.pi / T
    np.testing.assert_allclose(p, Z_ref / (1j * omega * 4.0 * np.pi * 1e-7))


def test_image_depth_vertical_reduces_to_horizontal_when_b_is_zero() -> None:
    rho = 100.0
    T = 300.0
    _, _, Z_ref, _ = layer_params(rho, T)
    p_h = image_depth_horizontal(Z_ref, T)
    p_v = image_depth_vertical(Z_ref, T, horizontal_wavenumber=0.0)
    np.testing.assert_allclose(p_v, p_h)
