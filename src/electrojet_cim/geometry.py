from __future__ import annotations

from math import inf

import numpy as np

MU0 = 4.0 * np.pi * 1e-7
EPS0 = 8.8541878128e-12


def _layer_impedance(rho: float, T: float) -> tuple[complex, complex]:
    omega = 2.0 * np.pi / T
    k = np.sqrt(1j * omega * MU0 / rho)
    Z = 1j * omega * MU0 / k
    return k, Z


def surface_impedance(earth_layers: list[tuple[float, float]], T: float) -> complex:
    """Recursive layered-earth surface impedance.

    Layer ordering is top to bottom. The final layer is treated as a half-space.
    """
    if not earth_layers:
        raise ValueError("earth_layers must contain at least one layer")

    # Wait (1981) recursion used by Pirjola & Viljanen (1998, Eq. 1).
    _, Z = _layer_impedance(earth_layers[-1][0], T)
    for rho, thickness in reversed(earth_layers[:-1]):
        if not np.isfinite(thickness) or thickness <= 0:
            raise ValueError("all layers except the half-space must have finite positive thickness")
        k, Z0 = _layer_impedance(rho, T)
        tanh_kd = np.tanh(k * thickness)
        # Input impedance of a finite-thickness layer terminated by the deeper stack.
        Z = Z0 * (Z + Z0 * tanh_kd) / (Z0 + Z * tanh_kd)
    return Z


def image_depth_horizontal(Z: complex, T: float) -> complex:
    """Complex image depth for the horizontal-current part.

    Pirjola & Viljanen 1998, Eq. 1: p = Z / (i * omega * mu0).
    Physically this is the complex depth that encodes the phase lag and decay of the earth response.
    """
    omega = 2.0 * np.pi / T
    return Z / (1j * omega * MU0)


def image_depth_vertical(Z: complex, T: float, horizontal_wavenumber: float = 0.0) -> complex:
    """Complex image depth for the vertical FAC part.

    Pirjola & Viljanen 1998, Eq. 2: p = Z / (i * omega * mu0 * (1 - b^2/k0^2)).
    The extra factor accounts for the wavenumber-dependent correction carried by the vertical current solution.
    """
    omega = 2.0 * np.pi / T
    k0 = omega * np.sqrt(MU0 * EPS0)
    denom = 1.0 - (horizontal_wavenumber**2) / (k0**2)
    return Z / (1j * omega * MU0 * denom)
