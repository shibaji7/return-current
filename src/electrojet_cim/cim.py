"""Complex image method (CIM) for the Fukushima-equivalent U-current.

Pirjola & Viljanen (1998, Ann. Geophys. 16, 1434-1444; "PV98") geometry, Fig. 1:
x north, y east, z down, earth surface at z = 0. The electrojet carries ``I0``
along +y from A = (0, -L/2) to B = (0, +L/2) at height ``h`` (z = -h). A
field-aligned current flows down into A and up out of B.

Below the ionosphere this U-current is equivalent (Fukushima 1976 for B; PV98
Appendix for the total horizontal E, to order (k0/k)^2) to a purely horizontal
system in the plane z = -h (PV98 Fig. 2):

* the line current A -> B;
* a radial current converging uniformly into A from all directions (total I0);
* a radial current diverging uniformly from B (total I0).

The earth is represented by the mirror image of that system, with reversed
currents, at the complex depth z = h + 2p, where p = Z/(i omega mu0) is the
plane-wave complex skin depth (PV98 eq. 1; Thomson & Weaver 1975). Surface
fields follow from the vector potential A of the real plus image currents:
B = curl A and E = -i omega A (PV98 eq. A12). Because the equivalent system is
divergence-free, A is too, and E carries no charge (gradient) term.

All closed forms below are analytic in the vertical distance, so the image
terms are evaluated with complex distances using principal square roots; for
Re(h + 2p) > 0 no branch cut is crossed.
"""
from __future__ import annotations

import numpy as np

from .geometry import MU0

_C = MU0 / (4.0 * np.pi)


def _line_y(current: complex, y1: float, y2: float, x, y, dz):
    """Vector potential A_y and field B of a straight current along +y.

    The wire runs from y = y1 to y = y2 at x = 0. ``dz`` = z_observer - z_wire
    (positive when the wire is above the observer). ``dz`` may be complex
    (image currents); only analytic functions of ``dz`` are used.

    Returns ``(A_y, B)`` with ``B`` of shape (3, ...).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    s2 = x * x + dz * dz
    s = np.sqrt(s2 + 0j)
    u1 = y1 - y
    u2 = y2 - y
    r1 = np.sqrt(u1 * u1 + s2 + 0j)
    r2 = np.sqrt(u2 * u2 + s2 + 0j)
    a_y = _C * current * (np.arcsinh(u2 / s) - np.arcsinh(u1 / s))
    coef = _C * current * (u2 / r2 - u1 / r1) / s2
    # B = mu0 I F / (4 pi s^2) * (y_hat x (x, 0, dz)) = ... * (dz, 0, -x)
    b = np.stack([coef * dz, np.zeros_like(coef), -coef * x])
    return a_y, b


def _radial(current: complex, yc: float, x, y, d):
    """Vector potential and field of a uniformly radial sheet current.

    The sheet carries ``current`` flowing radially *outward* from the point
    (0, yc), with surface density current / (2 pi rho), in a horizontal plane
    a vertical distance ``d`` from the observer (``d`` may be complex).

    PV98 eq. (A22): A_rho = mu0 I / (4 pi) * rho / (R + d), R = sqrt(rho^2 + d^2).
    For a sheet *above* the observer, B_phi = dA_rho/dd = -mu0 I rho / (4 pi R (R + d)),
    which is minus the field of a semi-infinite vertical current (Fukushima 1976).

    Returns ``(A, B_h)``: horizontal A (2, ...) and horizontal B (2, ...) for a
    sheet above the observer. B_z is zero by symmetry.
    """
    rx = np.asarray(x, dtype=float)
    ry = np.asarray(y, dtype=float) - yc
    rho2 = rx * rx + ry * ry
    big_r = np.sqrt(rho2 + d * d + 0j)
    a_over_rho = _C * current / (big_r + d)
    b_over_rho = -_C * current / (big_r * (big_r + d))
    a = np.stack([a_over_rho * rx, a_over_rho * ry])  # along rho_hat
    b = np.stack([-b_over_rho * ry, b_over_rho * rx])  # along phi_hat = z_hat x rho_hat
    return a, b


def equivalent_stream_function(I0: complex, L: float, x, y):
    """Stream function psi (A) of the Fukushima-equivalent horizontal system, J = (d_y psi, -d_x psi).

    The radial current converging into A = (0, -L/2) and diverging from B =
    (0, L/2) is the 2-D flow from a source at B to a sink at A, so

        psi = (I0 / 2 pi) Arg[(zeta - zeta_B) / (zeta - zeta_A)],   zeta = x + i y.

    Its contours are circular arcs through A and B: the current returns from B
    to A through the ionosphere, westward, on both sides. The principal Arg has
    its cut exactly on the segment AB, where psi jumps by -I0 from x < 0 to
    x > 0: that jump is the line current I0 along +y. psi = 0 on the y axis
    beyond the ends and tends to 0 far away.
    """
    zeta = np.asarray(x, dtype=float) + 1j * np.asarray(y, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):  # A and B themselves are singular
        ratio = (zeta - 0.5j * L) / (zeta + 0.5j * L)
    return I0 / (2.0 * np.pi) * np.angle(ratio)


def equivalent_system_free_space(I0: complex, L: float, h: float, x, y, z):
    """Free-space B of the Fukushima-equivalent horizontal system (no earth).

    Valid anywhere below the current plane (z > -h). Used to test Fukushima's
    theorem against the true U-current geometry.
    """
    dz = np.asarray(z, dtype=float) + h
    if np.any(dz <= 0):
        raise ValueError("observation points must lie below the ionospheric plane (z > -h)")
    _, b = _line_y(I0, -0.5 * L, 0.5 * L, x, y, dz)
    for current, yc in ((-I0, -0.5 * L), (I0, 0.5 * L)):
        _, b_rad = _radial(current, yc, x, y, dz)
        b = b + np.concatenate([b_rad, np.zeros_like(b_rad[:1])])
    return b


def cim_surface_fields(I0: complex, L: float, h: float, p: complex, omega: float, x, y):
    """Surface (z = 0) B and horizontal E of the U-current over a layered earth, by CIM.

    Parameters
    ----------
    I0, L, h : electrojet current (A), length (m) and height (m).
    p : complex image depth Z/(i omega mu0) (m); the image plane sits at z = h + 2p.
    omega : angular frequency (rad/s).
    x, y : surface coordinates (m), broadcastable.

    Returns ``(B, E)`` with shapes (3, ...) [T] and (2, ...) [V/m].
    """
    if not np.real(h + 2.0 * p) > 0:
        raise ValueError("CIM requires Re(h + 2p) > 0")
    d_img = h + 2.0 * p
    a_src, b_src = _line_y(I0, -0.5 * L, 0.5 * L, x, y, h)
    a_img, b_img = _line_y(-I0, -0.5 * L, 0.5 * L, x, y, -d_img)
    b = b_src + b_img
    a_x = np.zeros_like(a_src)
    a_y = a_src + a_img
    for current, yc in ((-I0, -0.5 * L), (I0, 0.5 * L)):
        a_s, b_s = _radial(current, yc, x, y, h)
        a_i, b_i = _radial(current, yc, x, y, d_img)
        # Image: reversed current below the observer -> A changes sign, B_h keeps it.
        a_x = a_x + a_s[0] - a_i[0]
        a_y = a_y + a_s[1] - a_i[1]
        b = b + np.concatenate([b_s + b_i, np.zeros_like(b_s[:1])])
    e = -1j * omega * np.stack([a_x, a_y])
    return b, e


def infinite_line_cim_surface_fields(I0: complex, h: float, p: complex, omega: float, x):
    """Surface fields of an infinite line current along +y at height h, by CIM.

    Line current plus its reversed image at depth h + 2p (the same image
    construction, Thomson & Weaver 1975). Derived here as the L -> infinity
    limit used to check the finite-length code; compare with Boteler &
    Pirjola (1998, GJI 132, 31-40) once that paper is available.

    Returns ``(B, E)``: B = (Bx, 0, Bz), E = (0, Ey).
    """
    x = np.asarray(x, dtype=float)
    d = h + 2.0 * p
    k = MU0 * I0 / (2.0 * np.pi)
    r_src2 = x * x + h * h
    r_img2 = x * x + d * d
    bx = k * (h / r_src2 + d / r_img2)
    bz = -k * (x / r_src2 - x / r_img2)
    ey = -1j * omega * k * 0.5 * np.log(r_img2 / r_src2 + 0j)
    zeros = np.zeros_like(bx)
    return np.stack([bx, zeros, bz]), np.stack([zeros, ey])
