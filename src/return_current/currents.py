"""Current density, running depth integrals and total-current quantities.

Two kinds of depth integral live here; keep them apart:

* **Closed form (exact).** :func:`total_current_infinite`,
  :func:`total_current_finite` and :func:`layer_current_breakdown` integrate
  the per-layer exponentials analytically. :func:`ampere_cumulative_current`
  gives the exact running integral ``H0 - H(z)`` (Ampere's law). These are
  the numbers to quote.
* **Trapezoidal (numerical).** :func:`cumulative_integral` is used for the
  cumulative Re/Im *plots*. Its endpoint is checked against the closed form in
  the test-suite (handoff criterion 5); it is not an independent derivation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .cases import EarthCase
from .earth_model import TwoLayerFields, two_layer_fields


# A finite-depth total whose complex relative error |I_fin - I_inf| / |I_inf|
# is below this is reported as "converged" in capture summaries.
CONVERGENCE_TOLERANCE = 0.02


@dataclass(frozen=True)
class CurrentCaptureRow:
    case: str
    T: float
    zmax: float
    infinite_current: complex
    finite_current: complex
    fraction_captured: float
    """|I_finite| / |I_infinite| in percent (magnitude only, as in the prototype)."""
    finite_phase_deg: float = 0.0
    relative_error: float = 0.0
    """|I_finite - I_infinite| / |I_infinite|: magnitude *and* phase error."""
    converged: bool = True

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- depth grids
def layered_depth_grid(
    d: float,
    zmax: float,
    n: int = 8000,
    z0: float = 0.0,
    min_points_per_layer: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Depth grid (m) from z0 to zmax that resolves the layer interface.

    Returns ``(z, in_layer1)``. When d < zmax the interface depth d appears
    twice: once flagged as layer 1 and once as layer 2. Fields are continuous
    at d but J = E / rho jumps by rho1 / rho2, so the duplicate lets plots draw
    the step exactly and lets the trapezoidal integral handle it without error
    (the zero-width interval contributes nothing). Points are shared between
    the layers in proportion to thickness, with a floor per layer.
    """
    if zmax <= z0:
        raise ValueError("zmax must exceed z0")
    if n < 4:
        raise ValueError("n must be at least 4")
    if d >= zmax:
        z = np.linspace(z0, zmax, n)
        return z, np.ones(n, dtype=bool)
    if d <= z0:
        z = np.linspace(z0, zmax, n)
        return z, np.zeros(n, dtype=bool)
    floor = min(min_points_per_layer, n // 2)
    n1 = int(np.clip(round(n * (d - z0) / (zmax - z0)), floor, n - floor))
    n2 = n - n1
    z = np.concatenate([np.linspace(z0, d, n1), np.linspace(d, zmax, n2)])
    in_layer1 = np.concatenate([np.ones(n1, dtype=bool), np.zeros(n2, dtype=bool)])
    return z, in_layer1


# ---------------------------------------------------------- pointwise profiles
def _check_matches(fields: TwoLayerFields, rho1: float, rho2: float, d: float) -> None:
    if not (np.isclose(rho1, fields.rho1) and np.isclose(rho2, fields.rho2) and np.isclose(d, fields.d)):
        raise ValueError(
            "rho1/rho2/d passed to current_density do not match the TwoLayerFields "
            f"they were given ({rho1}, {rho2}, {d}) vs ({fields.rho1}, {fields.rho2}, {fields.d})"
        )


def electric_field(fields: TwoLayerFields, z: np.ndarray, in_layer1: np.ndarray | None = None) -> np.ndarray:
    """Piecewise complex E(z) (V/m), same shape as z."""
    return fields.E(z, in_layer1)


def current_density(
    fields: TwoLayerFields,
    rho1: float,
    rho2: float,
    d: float,
    z: np.ndarray,
    in_layer1: np.ndarray | None = None,
) -> np.ndarray:
    """Piecewise complex J(z) = E(z) / rho(z) (A/m^2), same shape as z.

    Layer 1 is used where ``in_layer1`` is true (default: z <= d). rho1, rho2
    and d must match ``fields``; they are kept in the signature for
    compatibility with the handoff spec and are checked, not trusted.
    """
    _check_matches(fields, rho1, rho2, d)
    z_arr = np.asarray(z, dtype=float)
    mask = fields.layer1_mask(z_arr, in_layer1)
    rho = np.where(mask, fields.rho1, fields.rho2)
    return fields.E(z_arr, mask) / rho


def cumulative_integral(z: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Running trapezoidal integral of ``values`` over ``z``.

    Numerical, not closed form: used for the cumulative Re/Im visualisations.
    Works for real or complex input; the output has the input's shape and
    starts at 0. Repeated z values (zero-width intervals, e.g. the duplicated
    interface from :func:`layered_depth_grid`) contribute nothing.
    """
    z_arr = np.asarray(z, dtype=float)
    values_arr = np.asarray(values)
    if z_arr.ndim != 1 or values_arr.ndim != 1:
        raise ValueError("cumulative_integral expects 1-D arrays")
    if z_arr.shape != values_arr.shape:
        raise ValueError("z and values must have matching shapes")
    out = np.zeros_like(values_arr, dtype=np.result_type(values_arr, float))
    if z_arr.size < 2:
        return out
    dz = np.diff(z_arr)
    trapezoids = 0.5 * (values_arr[1:] + values_arr[:-1]) * dz
    out[1:] = np.cumsum(trapezoids)
    return out


def ampere_cumulative_current(
    fields: TwoLayerFields, z: np.ndarray, in_layer1: np.ndarray | None = None
) -> np.ndarray:
    """Exact running integral of J from the surface to z: H0 - H(z) (A/m).

    Follows from Ampere's law (-dH/dz = J for the horizontal fields), so it is
    an independent closed-form check on both the per-layer integrals and the
    trapezoidal curves.
    """
    return fields.H0 - fields.H(z, in_layer1)


# --------------------------------------------------- closed-form layer totals
def _layer1_integral(fields: TwoLayerFields, zb: float) -> complex:
    """Closed-form integral of J1 from 0 to zb (zb <= d).

    Prototype form: Z1 H0 / (rho1 (1-a)) [(1 - e^{-k1 zb})/k1 + a (e^{k1 zb} - 1)/k1],
    with a e^{k1 zb} rewritten as r e^{k1 (zb - 2d)} to avoid overflow.
    """
    k1 = fields.k1
    up = fields.r * (np.exp(k1 * (zb - 2 * fields.d)) - np.exp(-2 * k1 * fields.d))
    return complex(
        fields.Z1 * fields.H0 / (fields.rho1 * (1 - fields.a)) * ((1 - np.exp(-k1 * zb)) + up) / k1
    )


def _layer2_integral(fields: TwoLayerFields, zb: float) -> complex:
    """Closed-form integral of J2 from d to zb (zb may be np.inf)."""
    decay = 0.0 if np.isinf(zb) else np.exp(-fields.k2 * (zb - fields.d))
    return complex(fields.Ed * (1 - decay) / (fields.rho2 * fields.k2))


def layer_current_breakdown(
    rho1: float,
    rho2: float,
    d: float,
    T: float,
    H0: complex = 1.0 + 0j,
) -> tuple[complex, complex]:
    """Return (I1, I2): the closed-form current in layer 1 (0 -> d) and in the
    layer-2 half-space (d -> infinity), in A/m."""
    fields = two_layer_fields(rho1, rho2, d, T, H0)
    return _layer1_integral(fields, fields.d), _layer2_integral(fields, np.inf)


def total_current_infinite(rho1: float, rho2: float, d: float, T: float, H0: complex = 1.0 + 0j) -> complex:
    """Closed-form total current integrated from 0 to infinity (A/m).

    Computed as I1 + I2 from the per-layer integrals, *not* by returning H0.
    Ampere's law (I_total = H(0) - H(inf) = H0) says the result must equal H0
    exactly for any rho1, rho2, d, T; the test-suite checks that it does.
    """
    i1, i2 = layer_current_breakdown(rho1, rho2, d, T, H0)
    return i1 + i2


def total_current_finite(
    rho1: float,
    rho2: float,
    d: float,
    T: float,
    zmax: float,
    H0: complex = 1.0 + 0j,
) -> complex:
    """Closed-form current integrated only from 0 to zmax (A/m): what a
    simulation domain truncated at depth zmax captures.

    zmax <= d integrates layer 1 partially; zmax > d adds the full layer 1 and
    a partial layer-2 integral. Note that the domain needed for convergence
    scales with the skin depths (proportional to sqrt(T)); see
    :func:`total_current_summary` for a convergence flag.
    """
    if zmax < 0:
        raise ValueError("zmax must be non-negative")
    fields = two_layer_fields(rho1, rho2, d, T, H0)
    if zmax <= d:
        return _layer1_integral(fields, zmax)
    return _layer1_integral(fields, d) + _layer2_integral(fields, zmax)


def total_current_summary(
    cases: list[EarthCase],
    T: float,
    zmax: float,
    H0: complex = 1.0 + 0j,
    tolerance: float = CONVERGENCE_TOLERANCE,
) -> list[CurrentCaptureRow]:
    """Infinite- vs finite-depth total current for each case at period T.

    ``fraction_captured`` is |I_fin| / |I_inf| in percent (the prototype's
    metric). It hides phase error, so ``relative_error`` (complex) and the
    ``converged`` flag (relative_error < tolerance) are reported as well.

    TODO / warning: a fixed zmax does not suit all periods. Skin depths grow
    as sqrt(T), so 300 km converges well at T = 300 s but not at T = 3600 s.
    Any sweep over many periods should scale zmax with T (or use the
    infinite-depth closed form) rather than reuse a single value.
    """
    rows: list[CurrentCaptureRow] = []
    for case in cases:
        i_inf = total_current_infinite(case.rho1, case.rho2, case.d, T, H0=H0)
        i_fin = total_current_finite(case.rho1, case.rho2, case.d, T, zmax, H0=H0)
        rel_err = float(abs(i_fin - i_inf) / abs(i_inf))
        rows.append(
            CurrentCaptureRow(
                case=case.name,
                T=T,
                zmax=zmax,
                infinite_current=i_inf,
                finite_current=i_fin,
                fraction_captured=float(abs(i_fin) / abs(i_inf) * 100.0),
                finite_phase_deg=float(np.degrees(np.angle(i_fin / i_inf))),
                relative_error=rel_err,
                converged=rel_err < tolerance,
            )
        )
    return rows
