"""Two-layer, plane-wave-driven earth model (the physics core).

Layer 1 occupies 0 <= z <= d with resistivity rho1; layer 2 is a semi-infinite
half-space z > d with resistivity rho2. A horizontal surface field H0 (real by
convention, i.e. the 0-degree phase reference) oscillates at period T. Time
dependence is exp(+i*omega*t), displacement currents are neglected.

The equations are ported from the validated prototype
(``return_current_code/return_current_calc.py``; Boteler & Pirjola 2003):

    a     = r * exp(-2 k1 d),            r = (Z2 - Z1) / (Z2 + Z1)
    E1(z) = Z1 H0 [exp(-k1 z) + a exp(k1 z)] / (1 - a)
    H1(z) =    H0 [exp(-k1 z) - a exp(k1 z)] / (1 - a)
    E2(z) = E1(d) exp(-k2 (z - d)),      H2(z) = H1(d) exp(-k2 (z - d))

Numerical note: ``a * exp(k1 z)`` is evaluated as ``r * exp(k1 (z - 2d))``.
The two are algebraically identical, but the prototype form overflows to
``0 * inf = nan`` once d / skin_depth1 exceeds ~700 (thick or very conductive
top layers at short periods). The rewritten form never overflows for z <= d.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import physics_config


mu0 = physics_config()["physics"]["mu0"]


def layer_params(rho: float, T: float) -> tuple[float, complex, complex, float]:
    """Return (omega, k, Z, skin_depth) for a uniform medium of resistivity rho
    (ohm-m) at period T (s): angular frequency (rad/s), propagation constant
    k = sqrt(i omega mu0 / rho) (1/m), intrinsic impedance Z = i omega mu0 / k
    (ohm) and skin depth sqrt(2 rho / (omega mu0)) (m)."""
    omega = 2 * np.pi / T
    k = np.sqrt(1j * omega * mu0 / rho)
    Z = 1j * omega * mu0 / k
    skin_depth = np.sqrt(2 * rho / (omega * mu0))
    return omega, k, Z, skin_depth


@dataclass(frozen=True)
class TwoLayerFields:
    """Closed-form E and H in a two-layer earth. All field methods are
    vectorized over numpy arrays of depth z (m, positive downward).

    ``E1``/``H1`` are valid for 0 <= z <= d, ``E2``/``H2`` for z >= d. The
    piecewise ``E``/``H`` methods pick the right layer automatically; pass
    ``in_layer1`` to override the choice at z == d (see
    :func:`return_current.currents.layered_depth_grid`).
    """

    rho1: float
    rho2: float
    d: float
    T: float
    H0: complex = 1.0 + 0j
    omega: float = 0.0
    k1: complex = 0j
    k2: complex = 0j
    Z1: complex = 0j
    Z2: complex = 0j
    skin_depth1: float = 0.0
    skin_depth2: float = 0.0
    a: complex = 0j
    r: complex = 0j

    def _down(self, z: np.ndarray) -> np.ndarray:
        return np.exp(-self.k1 * z)

    def _up(self, z: np.ndarray) -> np.ndarray:
        # == a * exp(k1 z), written so it cannot overflow for z <= d.
        return self.r * np.exp(self.k1 * (z - 2 * self.d))

    def E1(self, z: np.ndarray | float) -> np.ndarray:
        z_arr = np.asarray(z, dtype=float)
        return self.Z1 * self.H0 * (self._down(z_arr) + self._up(z_arr)) / (1 - self.a)

    def H1(self, z: np.ndarray | float) -> np.ndarray:
        z_arr = np.asarray(z, dtype=float)
        return self.H0 * (self._down(z_arr) - self._up(z_arr)) / (1 - self.a)

    def E2(self, z: np.ndarray | float) -> np.ndarray:
        z_arr = np.asarray(z, dtype=float)
        return self.Ed * np.exp(-self.k2 * (z_arr - self.d))

    def H2(self, z: np.ndarray | float) -> np.ndarray:
        z_arr = np.asarray(z, dtype=float)
        return self.Hd * np.exp(-self.k2 * (z_arr - self.d))

    @property
    def Ed(self) -> complex:
        return complex(self.E1(self.d))

    @property
    def Hd(self) -> complex:
        return complex(self.H1(self.d))

    def layer1_mask(self, z: np.ndarray, in_layer1: np.ndarray | None = None) -> np.ndarray:
        z_arr = np.asarray(z, dtype=float)
        if in_layer1 is None:
            return z_arr <= self.d
        mask = np.asarray(in_layer1, dtype=bool)
        if mask.shape != z_arr.shape:
            raise ValueError("in_layer1 must have the same shape as z")
        return mask

    def _piecewise(self, z, in_layer1, f1, f2) -> np.ndarray:
        z_arr = np.asarray(z, dtype=float)
        mask = self.layer1_mask(z_arr, in_layer1)
        out = np.empty(z_arr.shape, dtype=complex)
        out[mask] = f1(z_arr[mask])
        out[~mask] = f2(z_arr[~mask])
        return out

    def E(self, z: np.ndarray | float, in_layer1: np.ndarray | None = None) -> np.ndarray:
        """Piecewise E(z) (V/m): layer 1 where in_layer1 (default z <= d)."""
        return self._piecewise(z, in_layer1, self.E1, self.E2)

    def H(self, z: np.ndarray | float, in_layer1: np.ndarray | None = None) -> np.ndarray:
        """Piecewise H(z) (A/m): layer 1 where in_layer1 (default z <= d)."""
        return self._piecewise(z, in_layer1, self.H1, self.H2)


def two_layer_fields(rho1: float, rho2: float, d: float, T: float, H0: complex = 1.0 + 0j) -> TwoLayerFields:
    """Solve the two-layer boundary-value problem for surface field H0 (A/m).

    Returns a :class:`TwoLayerFields` exposing E1, E2, H1, H2 (and piecewise
    E, H) plus Ed, Hd (fields at z = d), k1, k2, Z1, Z2 and both skin depths.
    """
    if rho1 <= 0 or rho2 <= 0:
        raise ValueError("resistivities must be positive")
    if T <= 0:
        raise ValueError("period T must be positive")
    if d < 0:
        raise ValueError("layer thickness d must be non-negative")
    omega1, k1, Z1, skin_depth1 = layer_params(rho1, T)
    _, k2, Z2, skin_depth2 = layer_params(rho2, T)
    r = (Z2 - Z1) / (Z2 + Z1)
    a = r * np.exp(-2 * k1 * d)
    return TwoLayerFields(
        rho1=float(rho1),
        rho2=float(rho2),
        d=float(d),
        T=float(T),
        H0=complex(H0),
        omega=omega1,
        k1=k1,
        k2=k2,
        Z1=Z1,
        Z2=Z2,
        skin_depth1=skin_depth1,
        skin_depth2=skin_depth2,
        a=a,
        r=r,
    )
