"""Drawing helpers for the return-current illustrations (3-D and map views).

Streamlines are contours of a stream function psi with J = (d_y psi, -d_x psi)
(x north, y east), drawn at equal steps so that every gap between adjacent
lines carries the same current. Map arrays here are indexed [i_north, i_east];
:func:`map_window` converts the spectral solver's [i_east, i_north] layout.
"""
from __future__ import annotations

import contourpy
import numpy as np
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
from scipy.interpolate import RegularGridInterpolator


class Arrow3D(FancyArrowPatch):
    """A filled 2-D arrow between two 3-D points, re-projected on every draw."""

    def __init__(self, start, end, **kwargs):
        super().__init__((0.0, 0.0), (0.0, 0.0), **kwargs)
        self._verts3d = tuple(zip(start, end, strict=True))

    def do_3d_projection(self, renderer=None):
        xs, ys, zs = proj3d.proj_transform(*self._verts3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return float(np.min(zs))


def map_window(grid_coords: np.ndarray, field: np.ndarray, east: float, north: float):
    """Crop a spectral-grid array (indexed [i_east, i_north] on ``grid_coords``)
    to |east| <= east, |north| <= north. Returns (east_c, north_c, F[i_north, i_east])."""
    ie = np.abs(grid_coords) <= east + 1e-6
    i_n = np.abs(grid_coords) <= north + 1e-6
    return grid_coords[ie], grid_coords[i_n], field[np.ix_(ie, i_n)].T


def contour_paths(east_c: np.ndarray, north_c: np.ndarray, psi: np.ndarray, levels) -> list[tuple[float, np.ndarray]]:
    """Streamlines psi = level as (level, points (n, 2) in (east, north)). NaN or
    masked values (e.g. on a branch cut) break the lines there."""
    gen = contourpy.contour_generator(x=east_c, y=north_c, z=np.ma.masked_invalid(psi), line_type="Separate")
    out = []
    for level in levels:
        for line in gen.lines(float(level)):
            if len(line) >= 2:
                out.append((float(level), np.asarray(line)))
    return out


class FlowField:
    """Current direction J = (J_east, J_north) from psi on a map grid."""

    def __init__(self, east_c: np.ndarray, north_c: np.ndarray, psi: np.ndarray):
        d_north, d_east = np.gradient(psi, north_c, east_c)
        kw = dict(bounds_error=False, fill_value=np.nan)
        self._je = RegularGridInterpolator((north_c, east_c), -d_north, **kw)
        self._jn = RegularGridInterpolator((north_c, east_c), d_east, **kw)

    def __call__(self, east: float, north: float) -> np.ndarray:
        p = np.array([[north, east]])
        return np.array([self._je(p)[0], self._jn(p)[0]])


def arrow_sites(path: np.ndarray, flow: FlowField, min_length: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Where to put arrowheads on one streamline, and which way they point.

    At every crossing of the midplane (east = 0) if there is one, else at the
    middle (by length) of the line. Each site is (point (east, north), unit
    direction along the current). Lines shorter than ``min_length`` get none."""
    seg = np.diff(path, axis=0)
    length = np.hypot(seg[:, 0], seg[:, 1])
    if length.sum() < min_length:
        return []
    sites = []
    e = path[:, 0]
    cross = np.flatnonzero(np.sign(e[:-1]) * np.sign(e[1:]) < 0)
    if cross.size:
        for i in cross:
            t = e[i] / (e[i] - e[i + 1])
            sites.append((i, path[i] + t * seg[i]))
    else:
        s = np.concatenate([[0.0], np.cumsum(length)])
        i = int(np.clip(np.searchsorted(s, 0.5 * s[-1]) - 1, 0, len(seg) - 1))
        sites.append((i, path[i] + 0.5 * seg[i]))
    out = []
    for i, point in sites:
        tangent = seg[i] / max(length[i], 1e-30)
        j = flow(point[0], point[1])
        if not np.all(np.isfinite(j)) or np.hypot(*j) == 0:
            continue
        out.append((point, tangent * np.sign(np.dot(tangent, j))))
    return out


def thin_sites(sites: list[tuple[np.ndarray, np.ndarray]], min_sep: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Drop arrow sites closer than ``min_sep`` to one already kept (where streamlines bunch)."""
    kept: list[tuple[np.ndarray, np.ndarray]] = []
    for point, direction in sites:
        if all(np.hypot(*(point - q)) >= min_sep for q, _ in kept):
            kept.append((point, direction))
    return kept
