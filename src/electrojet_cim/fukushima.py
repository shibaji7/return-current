"""Free-space check of Fukushima's (1976) theorem for the PV98 U-current.

The true U-current (vertical field-aligned current down into A, electrojet
A -> B, vertical current up out of B) is summed segment by segment with the
finite-wire Biot-Savart law. Below the ionosphere its field must equal that of
the purely horizontal equivalent system (line plus radial currents,
:func:`electrojet_cim.cim.equivalent_system_free_space`). The two share no
code, so their agreement tests both Fukushima's theorem and the radial-current
closed forms used by the CIM.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import MU0


@dataclass(frozen=True)
class StraightCurrentSegment:
    start: np.ndarray
    end: np.ndarray
    current: complex


def segment_bfield(segment: StraightCurrentSegment, x, y, z) -> np.ndarray:
    """Biot-Savart field (T) of a finite straight segment, shape (3, ...).

    B = mu0 I / (4 pi) (ra x rb) (|ra| + |rb|) / (|ra| |rb| (|ra| |rb| + ra . rb)),
    with ra = r - start and rb = r - end. Points on the segment's line return 0.
    """
    x, y, z = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (x, y, z)))
    r = np.stack([x, y, z])
    shape = (3,) + (1,) * x.ndim
    ra = r - np.asarray(segment.start, dtype=float).reshape(shape)
    rb = r - np.asarray(segment.end, dtype=float).reshape(shape)
    cross = np.cross(ra, rb, axis=0)
    na = np.linalg.norm(ra, axis=0)
    nb = np.linalg.norm(rb, axis=0)
    denom = na * nb * (na * nb + np.sum(ra * rb, axis=0))
    on_line = np.sum(cross * cross, axis=0) <= 1e-24 * (na * nb) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        b = MU0 * segment.current / (4.0 * np.pi) * cross * (na + nb) / denom
    return np.where(on_line, 0.0, b)


def u_current_segments(I0: complex, L: float, h: float, top: float = 1.0e9) -> list[StraightCurrentSegment]:
    """The true U-current: FAC down into A, electrojet A -> B along +y, FAC up out of B.

    ``top`` is the height (m) at which the field-aligned currents are cut; the
    truncation error at the ground is of order (distance / top).
    """
    a = np.array([0.0, -0.5 * L, -h])
    b = np.array([0.0, 0.5 * L, -h])
    up_a = np.array([0.0, -0.5 * L, -top])
    up_b = np.array([0.0, 0.5 * L, -top])
    return [
        StraightCurrentSegment(up_a, a, I0),
        StraightCurrentSegment(a, b, I0),
        StraightCurrentSegment(b, up_b, I0),
    ]


def u_current_bfield_free_space(I0: complex, L: float, h: float, x, y, z, top: float = 1.0e9) -> np.ndarray:
    """Free-space B of the true U-current at (x, y, z) (no earth)."""
    total = None
    for seg in u_current_segments(I0, L, h, top):
        b = segment_bfield(seg, x, y, z)
        total = b if total is None else total + b
    return total
