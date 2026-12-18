"""Illustrations: where are the return currents? (after PV98 Fig. 1 and 2).

Exact, not a cartoon: every line is a streamline (a contour of a stream
function psi, J = (d_y psi, -d_x psi)) of a computed current, drawn at equal
steps so that each gap carries the same current, in kA.

* Ionosphere: the electrojet I0 from A to B with field-aligned currents (FACs)
  down into A and up out of B (PV98 Fig. 1). Below the ionosphere this equals
  the line plus radial currents into A and out of B (PV98 Fig. 2), whose
  streamlines are circular arcs through A and B: the equivalent current
  returns westward through the ionosphere, I0/2 on each side.
* Earth (uniform 100 ohm m, 300 s): on each plane, all the induced current
  below that depth, depth-integrated (the real part, at the instant the
  electrojet current peaks; :func:`electrojet_cim.depth.current_below`). It is
  horizontal and divergence-free, so it closes in loops: a reversed, smoothed
  mirror of the equivalent system.

* Coast (draft): the same view over the 100 km shelf of docs/07, coastline
  under the electrojet, from the coupled 2.5-D FEM (PV98 earth;
  :meth:`induction_fem.fem25d_coupled.Coupled25DSolution.stream_function`).
  The lines bend and crowd where the conductance jumps, at the coastline and
  the shelf edge. About 2 min for the FEM; ``--reuse`` reads its cache.

Writes concept_3d (Figure 6.1), concept_mirror (Figure 6.2) and the draft
concept_3d_coast to outputs/illustrations/; ``--docs`` copies the first two
to docs/figures/.
"""
from __future__ import annotations

import argparse
import pickle
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from electrojet_cim.cim import equivalent_stream_function  # noqa: E402
from electrojet_cim.depth import current_below, skin_depth  # noqa: E402
from electrojet_cim.fields import DEFAULT_GRID  # noqa: E402
from electrojet_cim.illustrate import (  # noqa: E402
    Arrow3D,
    FlowField,
    arrow_sites,
    contour_paths,
    map_window,
    thin_sites,
)
from electrojet_cim.plotting import (  # noqa: E402
    GROUND_COLOR,
    SOURCE_COLOR,
    _draw_u_current,
    _map_axes,
    direction_arrowhead,
)
from electrojet_cim.spectral import u_current_spectrum  # noqa: E402
from induction_fem import ShelfModel  # noqa: E402
from induction_fem.fem25d_coupled import u_current_coupled  # noqa: E402
from return_current.style import (  # noqa: E402
    FONTS,
    PALETTE,
    apply_style,
    check_print_legibility,
    figure_size,
    panel_label,
    save_figure,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "illustrations"
DOCS_FIGURES = PROJECT_ROOT / "docs" / "figures"
I0, L, H, T = 1e6, 1e6, 110e3, 300.0
EAST, NORTH = 1500e3, 1000e3  # map half-widths (m)
NORTH_3D = 1200e3  # the 3-D planes: wide enough that the loop at one skin depth closes
RHO = 100.0  # uniform earth (ohm m): delta = 87 km at 300 s
PLANES = (0.0, 1.0, 2.0)  # plane depths in skin depths
DI = 50e3  # current between adjacent lines (A): the mirror figure, and the earth in 3-D
DI_ION = 100e3  # between the ionospheric arcs in 3-D
FAC_TOP = 120.0  # km drawn above the ionosphere
FS = FONTS["annotation_pt"]


def compute(planes=PLANES, north: float = NORTH) -> dict:
    """Stream functions (A) of all the earth current below each plane, on the map window."""
    grid = DEFAULT_GRID
    c = grid.sorted_coords()
    jx, jy = u_current_spectrum(grid, I0, L)
    delta = skin_depth(RHO, T)
    depths = [m * delta for m in planes]
    out = {"delta": delta, "below": {}, "names": {}}
    for z, psi in zip(depths, current_below(grid, jx, jy, H, T, RHO, depths), strict=True):
        out["east"], out["north"], out["below"][z] = map_window(c, psi.real, EAST, north)
        out["names"][z] = (r"$z$ = 0: all the earth current" if z == 0.0
                           else rf"below $z$ = {z / delta:g}$\,\delta$ ({z / 1e3:.0f} km)")
    out["psi_K"] = out["below"][0.0]  # below the surface: all of it, the depth-integrated current K
    return out


def westward_under_electrojet(east: np.ndarray, north: np.ndarray, psi: np.ndarray) -> float:
    """Current (A) flowing west under the electrojet's middle, between the
    extremes of psi along the midplane (J_east = -d psi / d north); negative
    if it flows east there."""
    line = psi[:, int(np.argmin(np.abs(east)))]
    i_max, i_min = int(np.argmax(line)), int(np.argmin(line))
    span = float(line[i_max] - line[i_min])
    return span if north[i_max] > north[i_min] else -span


COAST_CACHE = OUT_DIR / "concept_coast_cache.pkl"
COAST_PLANES = (1.0, 2.0)  # deeper planes, in delta* of the PV98 land column
DI_COAST = 25e3  # finer, so that the lines show the bends at the coastline and the shelf edge
ZONE_COLORS = {"land": "#E9E2D0", "shelf": "#E4EEF5", "slope": "#CFDFEC", "ocean": "#BCD1E4"}


@dataclass(frozen=True)
class _ShelfWithPlanes(ShelfModel):
    """The shelf model with mesh lines at the planes' depths, so that 'all the
    current below a plane' is a sum over whole element rows."""

    planes: tuple = ()

    @property
    def z_lines(self) -> list[float]:
        return super().z_lines + [float(d) for d in self.planes]


def compute_coast(reuse: bool = False) -> dict:
    """Stream functions (A) of all the earth current below each plane, over the
    100 km shelf of docs/07 with the coastline under the electrojet."""
    if reuse and COAST_CACHE.exists():
        return pickle.loads(COAST_CACHE.read_bytes())
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from make_fem_shelf_figures import (  # noqa: PLC0415  # noqa: PLC0415
        D_OCEAN,
        D_SHELF,
        DSTAR,
        EARTH,
        SLOPE,
        SPEC,
        WIDTH,
    )

    from induction_fem import shelf_steps  # noqa: PLC0415

    depths = tuple(m * DSTAR for m in COAST_PLANES)
    model = _ShelfWithPlanes(EARTH, shelf_steps(D_SHELF, WIDTH, SLOPE, D_OCEAN), coast_y=0.0, planes=depths)
    regions = {"ocean": model.ocean_mask, **{f"below {d}": (lambda x, z, d=d: z >= d) for d in depths}}
    sol = u_current_coupled(model, T, I0, L, H, spec=SPEC, regions=regions)
    east = np.linspace(-EAST, EAST, 301)
    north = np.unique(np.concatenate([np.linspace(-NORTH_3D, NORTH_3D, 241), np.arange(-200e3, 50e3 + 1.0, 2e3)]))
    out = {"dstar": DSTAR, "east": east, "north": north, "below": {}, "names": {}, "west": {}, "step": DI_COAST,
           "seconds": sol.info["seconds"], "n_unknowns": sol.n_unknowns}
    out["below"][0.0] = sol.stream_function(north, east).real
    out["names"][0.0] = r"$z$ = 0: all the earth current"
    for m, d in zip(COAST_PLANES, depths, strict=True):
        assert np.any(np.isclose(sol.z, d, rtol=0, atol=1.0)), "no mesh line at the plane"
        out["below"][d] = sol.stream_function(north, east, f"below {d}").real
        out["names"][d] = rf"below $z$ = {m:g}$\,\delta^*$ ({d / 1e3:.0f} km)"
    # how well each psi gives its current: div K = 0 only for all of it (J_z crosses a deeper plane)
    out["psi_error"] = {}
    for d, region in zip([0.0, *depths], ["all", *[f"below {d}" for d in depths]], strict=True):
        K = sol.sheet_current(north, east, region).real
        far = np.all(np.abs(north[:, None] - np.array(model.y_lines)[None]) > 10e3, axis=1)
        d_north = np.gradient(out["below"][d], north, axis=0)
        out["psi_error"][d] = float(np.max(np.abs(-d_north - K[1])[far][:, 1:-1]) / np.max(np.abs(K)))
    # the sea's share of the return under the electrojet, between the extremes of psi on the midplane
    line = out["below"][0.0][:, int(np.argmin(np.abs(east)))]
    lo, hi = sorted((north[np.argmin(line)], north[np.argmax(line)]))
    xc, K_all = sol.midplane_current("all")
    _, K_sea = sol.midplane_current("ocean")
    strip = (xc > lo) & (xc < hi)
    dx = np.diff(sol.x)
    out["sea_share"] = float(np.sum((K_sea.real * dx)[strip]) / np.sum((K_all.real * dx)[strip]))
    # under the electrojet (in that strip), integrated directly: psi is approximate on the deeper planes
    for d, region in zip([0.0, *depths], ["all", *[f"below {d}" for d in depths]], strict=True):
        out["west"][d] = -float(np.sum((sol.midplane_current(region)[1].real * dx)[strip]))
    steps = model.steps
    shelf_edge, foot = -steps[1][0], -steps[-1][0]
    out["zones"] = [("land", 0.0, NORTH_3D, ZONE_COLORS["land"]),
                    (f"shelf, {steps[0][1]:.0f} m", shelf_edge, 0.0, ZONE_COLORS["shelf"]),
                    ("slope", foot, shelf_edge, ZONE_COLORS["slope"]),
                    (f"deep ocean, {steps[-1][1] / 1e3:.0f} km", -NORTH_3D, foot, ZONE_COLORS["ocean"])]
    COAST_CACHE.parent.mkdir(parents=True, exist_ok=True)
    COAST_CACHE.write_bytes(pickle.dumps(out))
    return out


def _levels(psi: np.ndarray, step: float) -> np.ndarray:
    top = np.nanmax(np.abs(psi))
    n = int(np.floor(top / step + 0.5))
    pos = step * (np.arange(n) + 0.5)
    return np.concatenate([-pos[::-1], pos])


# ----------------------------------------------------------------------------- 3-D
def _plane(ax, z: float, color: str, alpha: float, zorder: float, half: tuple | None = None) -> None:
    e, n = (EAST / 1e3, NORTH / 1e3) if half is None else half
    poly = Poly3DCollection([[(-e, -n, z), (e, -n, z), (e, n, z), (-e, n, z)]], facecolor=color, alpha=alpha,
                            edgecolor=PALETTE["ink_secondary"], linewidth=0.4, zorder=zorder)
    ax.add_collection3d(poly)


def _strip(ax, n0: float, n1: float, z: float, color: str, zorder: float) -> None:
    """An east-west strip of a plane between norths n0 and n1 (km)."""
    e = EAST / 1e3
    poly = Poly3DCollection([[(-e, n0, z), (e, n0, z), (e, n1, z), (-e, n1, z)]], facecolor=color, alpha=0.85,
                            edgecolor="none", zorder=zorder)
    ax.add_collection3d(poly)


def _arrow3d(ax, point, direction, z, color, size=8.0, half=25.0, zorder=10, lw=0.8) -> None:
    p = np.asarray(point, float) / 1e3
    d = np.asarray(direction, float) * half
    ax.add_artist(Arrow3D((p[0] - d[0], p[1] - d[1], z), (p[0] + d[0], p[1] + d[1], z),
                          arrowstyle="-|>,head_length=0.55,head_width=0.28", mutation_scale=size, color=color,
                          linewidth=lw, shrinkA=0.0, shrinkB=0.0, zorder=zorder))


def _streamlines_3d(ax, east, north, psi, levels, z, color, lw, zorder, dashes=None, keep_clear=None,
                    arrow_size=10.0) -> None:
    flow = FlowField(east, north, psi)
    sites = []
    for _, path in contour_paths(east, north, psi, levels):
        kw = dict(color=color, linewidth=lw, zorder=zorder, solid_capstyle="round")
        if dashes:
            kw["dashes"] = dashes
        ax.plot(path[:, 0] / 1e3, path[:, 1] / 1e3, np.full(len(path), z), **kw)
        sites += arrow_sites(path, flow, min_length=200e3)
    if keep_clear is not None:  # e.g. no arrowheads on top of the electrojet's own
        sites = [(q, d) for q, d in sites if not keep_clear(q)]
    for point, direction in thin_sites(sites, 200e3):
        _arrow3d(ax, point, direction, z, color, size=arrow_size, zorder=zorder + 0.05, lw=lw)


# water depth classes of a real map (m): land, shelf, slope and rise, deep ocean
MAP_DEPTHS = (-1.0, 0.5, 200.0, 2000.0, 1e5)
MAP_COLORS = (ZONE_COLORS["land"], ZONE_COLORS["shelf"], ZONE_COLORS["slope"], ZONE_COLORS["ocean"])
MAP_NAMES = ("land", "shelf, < 200 m", "slope, 0.2–2 km", "ocean, > 2 km")


def _map_plane(ax, m: dict, zk: float, base: float, backing: dict) -> None:
    """A real map on the surface plane: water depth classes, the coastline
    (thick) and the 200 m shelf edge (thin), place names, and the electrojet's
    footprint. ``m`` holds east and north (m, 1-D), depth (m, [north, east];
    0 on land) and places [(name, east, north, side)]."""
    E, N = np.meshgrid(m["east"] / 1e3, m["north"] / 1e3)
    cs = ax.contourf(E, N, m["depth"], levels=MAP_DEPTHS, colors=MAP_COLORS, zdir="z", offset=zk, alpha=0.9)
    cs.set_zorder(base)
    for level, color, lw in ((0.5, PALETTE["ink"], 0.8), (200.0, PALETTE["ink_secondary"], 0.4)):
        cl = ax.contour(E, N, m["depth"], levels=[level], colors=[color], linewidths=lw, zdir="z", offset=zk)
        cl.set_zorder(base + 0.05)
    for name, e, n, side in m["places"]:  # side: where a point's label goes ("left"/"right"), None for a region
        e, n = e / 1e3, n / 1e3
        if side:
            ax.plot([e], [n], [zk], marker="o", markersize=2.5, color=PALETTE["ink"], zorder=20)
        shift = {"left": -25, "right": 25}.get(side, 0)
        ax.text(e + shift, n, zk, name, fontsize=FS, color=PALETTE["ink"], style="italic",
                ha={"left": "right", "right": "left"}.get(side, "center"), va="center", zorder=20,
                bbox={**backing, "alpha": 0.6})
    ax.plot([-0.5 * L / 1e3, 0.5 * L / 1e3], [0.0, 0.0], [zk, zk], color=SOURCE_COLOR, linewidth=1.0,
            dashes=(2, 1.5), zorder=base + 0.2)


def fig_3d(data: dict, v: dict | None = None):
    """PV98 Fig. 1 in perspective: FACs, electrojet, equivalent return arcs and,
    on planes at depth, all the earth current below each plane. ``data["zones"]``
    (name, north from, north to, colour) colours the surface by land and sea."""
    v = VIEW if v is None else v
    apply_style()
    compact = v.get("compact", False)  # planes, lines and arrows only: the words go in the caption
    fig = plt.figure(figsize=figure_size(v.get("width", "double"), v["height_mm"]))
    ax = fig.add_axes(v.get("rect", [0.0, 0.0, 1.0, 1.0]), projection="3d", computed_zorder=False)
    ax.set_axis_off()
    h = v.get("ion_height_km", H / 1e3)  # drawn height of the ionosphere (raised in the view from above)
    e_km = float(np.max(data["east"])) / 1e3 if data.get("map") else EAST / 1e3
    n_km = float(np.max(data["north"])) / 1e3
    planes = sorted(data["below"])
    zmin = -planes[-1] / 1e3
    ax.set_xlim(-e_km, e_km)
    ax.set_ylim(-n_km, n_km)
    fac = v.get("fac_top_km", FAC_TOP)  # drawn length of the field-aligned currents
    ax.set_zlim(zmin, h + fac)
    ax.set_box_aspect((2 * e_km, 2 * n_km, (h + fac - zmin) * v["exaggeration"]), zoom=v["zoom"])
    ax.view_init(elev=v["elev"], azim=v["azim"])
    east, north = data["east"], data["north"]
    step = data.get("step", DI)
    deep_step = data.get("deep_step", step)  # finer lines on the deeper planes, if given
    levels = _levels(data["below"][0.0], step)
    backing = dict(facecolor=PALETTE["white"], edgecolor="none", alpha=0.85, pad=0.6)
    sub = dict(fontsize=FS, color=PALETTE["ink_secondary"], ha="left", va="center", zorder=20, bbox=backing)

    # earth, bottom up: all the current below each plane, at DI per line
    for i, z in enumerate(reversed(planes)):
        zk, top = -z / 1e3, z == 0.0
        base = 1.0 + 0.5 * i
        if top and data.get("map"):
            _map_plane(ax, data["map"], zk, base, backing)
        elif top and data.get("zones"):
            for _, n0, n1, color in data["zones"]:
                _strip(ax, n0 / 1e3, n1 / 1e3, zk, color, zorder=base)
            for _, n0, _, _ in data["zones"][1:]:  # the coastline and the steps offshore
                ax.plot([-e_km, e_km], [n0 / 1e3] * 2 if n0 < 0 else [0.0, 0.0], [zk, zk],
                        color=PALETTE["ink_secondary"], linewidth=0.5, zorder=base + 0.05)
            ax.plot([-e_km, e_km], [0.0, 0.0], [zk, zk], color=PALETTE["ink"], linewidth=0.9, zorder=base + 0.05)
            for name, n0, n1, _ in data["zones"]:
                if name != "slope":  # at the west end, inside the plane
                    ax.text(-0.97 * e_km, 0.5 * (max(n0, -n_km * 1e3) + min(n1, n_km * 1e3)) / 1e3, zk, name,
                            fontsize=FS, color=PALETTE["ink"], style="italic", ha="left", va="center",
                            zorder=20, bbox={**backing, "alpha": 0.6})
            # where the electrojet is, straight above
            ax.plot([-0.5 * L / 1e3, 0.5 * L / 1e3], [0.0, 0.0], [zk, zk], color=SOURCE_COLOR, linewidth=1.0,
                    dashes=(2, 1.5), zorder=base + 0.2)
        else:
            _plane(ax, zk, "#E9E2D0" if top else PALETTE["light_grey"], 0.55, zorder=base,
                   half=(e_km, n_km) if data.get("map") else None)
        psi = data["below"][z]
        plane_step = step if top else deep_step
        fine = plane_step != step
        _streamlines_3d(ax, east, north, psi, levels if not fine else _levels(psi, plane_step), zk, GROUND_COLOR,
                        1.7 if top else (1.0 if fine else 1.4), zorder=base + 0.1)
        west = data["west"][z] if "west" in data else westward_under_electrojet(east, north, psi)
        flow = f"{abs(west) / 1e3:.0f} kA {'west' if west > 0 else 'east'} under the electrojet"
        if top and "sea_share" in data:
            flow += f"\n({data['sea_share']:.0%} of it in the sea)"
        if fine:
            flow += f"\n({plane_step / 1e3:g} kA between lines)"
        if np.abs(psi).max() < plane_step / 2:  # below the lowest line level
            flow += "\n(less than one line)"
        if compact:
            ax.text(1.04 * e_km, -n_km, zk, data["short_names"][z], **sub)
        else:
            ax.text(1.04 * e_km, -n_km, zk, f"{data['names'][z]}\n{flow}", **sub)

    # ionosphere: equivalent return arcs (Fukushima), electrojet and FACs
    NN, EE = np.meshgrid(north, east, indexing="ij")
    psi_eq = equivalent_stream_function(I0, L, NN, EE).real
    psi_eq[(np.abs(NN) < 25e3) & (np.abs(EE) <= 0.5 * L + 25e3)] = np.nan  # the cut along the electrojet
    _plane(ax, h, PALETTE["white"], 0.12, zorder=5, half=(e_km, n_km) if data.get("map") else None)
    _streamlines_3d(ax, east, north, psi_eq, _levels(np.array([0.5 * I0]), DI_ION), h, SOURCE_COLOR, 1.2,
                    zorder=6, dashes=(3, 1.6), keep_clear=lambda q: abs(q[0]) < 0.5 * L and abs(q[1]) < 260e3)
    raised = "" if np.isclose(h, H / 1e3) else f",\n{H / 1e3:.0f} km; drawn higher"
    ax.text(1.04 * e_km, -n_km, h, r"$z$ = $-h$" if compact else rf"$z$ = $-h$ (ionosphere{raised})", **sub)
    a, b = -0.5 * L / 1e3, 0.5 * L / 1e3
    ax.plot([a, b], [0, 0], [h, h], color=SOURCE_COLOR, linewidth=2.6, zorder=8, solid_capstyle="butt")
    _arrow3d(ax, (0.0, 0.0), (1.0, 0.0), h, SOURCE_COLOR, size=14, half=70, zorder=9, lw=2.6)
    for x0, sign in ((a, -1.0), (b, 1.0)):
        ax.plot([x0, x0], [0, 0], [h, h + fac], color=SOURCE_COLOR, linewidth=2.0, zorder=8)
        mid = h + 0.55 * fac
        ax.add_artist(Arrow3D((x0, 0.0, mid - sign * 15), (x0, 0.0, mid + sign * 15),
                              arrowstyle="-|>,head_length=0.55,head_width=0.28", mutation_scale=13,
                              color=SOURCE_COLOR, linewidth=2.0, shrinkA=0, shrinkB=0, zorder=9))

    if compact:
        _compass(ax, e_km, n_km, zmin)
        return fig
    # labels
    red = dict(fontsize=FS, color=SOURCE_COLOR, zorder=20, bbox=backing)
    ax.text(b + 30, 0, h + fac, "field-aligned\ncurrent (up)", ha="left", va="top", **red)
    ax.text(a - 30, 0, h + fac, "field-aligned\ncurrent (down)", ha="right", va="top", **red)
    ax.text(0, 0, h + 0.3 * fac, f"electrojet, {I0 / 1e6:g} MA east", ha="center", va="bottom", **red)
    ax.text(-e_km, -n_km, h, f"equivalent return (Fukushima):\n{0.5 * I0 / 1e3:.0f} kA west on each side  ",
            ha="right", va="center", **red)
    ax.text(-e_km, -n_km, 0.0, "induced earth\ncurrent  ", fontsize=FS, color=GROUND_COLOR, ha="right",
            va="center", zorder=20)
    blue = (f"{step / 1e3:.0f} kA between lines" if deep_step == step else
            f"{step / 1e3:.0f} kA between lines at $z$ = 0, {deep_step / 1e3:g} kA deeper")
    fig.text(0.015, 0.02, f"Dashed: {DI_ION / 1e3:.0f} kA between arcs.  Solid blue: {blue}, all the current "
             "below the plane.", fontsize=FS, color=PALETTE["ink_secondary"], ha="left", va="bottom")
    if data.get("map"):
        from matplotlib.patches import Patch  # noqa: PLC0415

        handles = [Patch(facecolor=c, edgecolor=PALETTE["ink_secondary"], linewidth=0.4, label=n)
                   for c, n in zip(MAP_COLORS, MAP_NAMES, strict=True)]
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.045), ncols=4, frameon=False,
                   fontsize=FS, handlelength=1.4, columnspacing=1.2)
    _compass(ax, e_km, n_km, zmin)
    return fig


def _compass(ax, e_km: float, n_km: float, zmin: float) -> None:
    """On the front-left corner of the deepest plane, which has no lines to clash with."""
    e0, n0 = -e_km + 150, -n_km + 150
    for d, lab in (((300, 0), "E"), ((0, 450), "N")):
        ax.add_artist(Arrow3D((e0, n0, zmin), (e0 + d[0], n0 + d[1], zmin),
                              arrowstyle="-|>,head_length=0.5,head_width=0.25", mutation_scale=8,
                              color=PALETTE["ink"], linewidth=0.8, zorder=20))
        ax.text(e0 + 1.3 * d[0], n0 + 1.2 * d[1], zmin, lab, fontsize=FS, ha="center", va="center", zorder=20)


# ----------------------------------------------------------------------------- map views
def _streamlines_2d(ax, east, north, psi, levels, color, lw, dashes=None) -> None:
    flow = FlowField(east, north, psi)
    sites = []
    for _, path in contour_paths(east, north, psi, levels):
        kw = dict(color=color, linewidth=lw, zorder=2)
        if dashes:
            kw["dashes"] = dashes
        ax.plot(path[:, 0] / 1e3, path[:, 1] / 1e3, **kw)
        sites += arrow_sites(path, flow, min_length=300e3)
    for point, direction in thin_sites(sites, 70e3):
        direction_arrowhead(ax, point[0] / 1e3, point[1] / 1e3, 22 * direction[0], 22 * direction[1],
                            color=color, linewidth=lw, size=8.0, zorder=3)


def fig_mirror(data: dict):
    """PV98 Fig. 2 and its mirror: (a) the equivalent ionospheric current,
    (b) the depth-integrated earth current, at the same current per line."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=figure_size("double", 66), layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.06)
    east, north = data["east"], data["north"]
    NN, EE = np.meshgrid(north, east, indexing="ij")
    psi_eq = equivalent_stream_function(I0, L, NN, EE).real
    psi_eq[(np.abs(NN) < 25e3) & (np.abs(EE) <= 0.5 * L + 25e3)] = np.nan
    levels = _levels(np.array([0.5 * I0]), DI)
    ax = axes[0]
    _streamlines_2d(ax, east, north, psi_eq, levels, SOURCE_COLOR, 0.7)
    _draw_u_current(ax, L / 1e3)
    _map_axes(ax, "Ionosphere: electrojet and equivalent return", hstep=500, vstep=500)
    ax = axes[1]
    _streamlines_2d(ax, east, north, data["psi_K"].real, levels, GROUND_COLOR, 0.9)
    ax.plot([-0.5 * L / 1e3, 0.5 * L / 1e3], [0, 0], color=SOURCE_COLOR, linewidth=0.8, dashes=(2, 1.5), zorder=1)
    _map_axes(ax, "Earth: induced current, depth-integrated", hstep=500, vstep=500)
    for ax, letter in zip(axes, "ab", strict=True):
        ax.set_xlim(-EAST / 1e3, EAST / 1e3)
        ax.set_ylim(-NORTH / 1e3, NORTH / 1e3)
        panel_label(ax, letter)
    axes[1].set_ylabel("")
    axes[1].text(0.98, 0.03, rf"{DI / 1e3:.0f} kA between lines", transform=axes[1].transAxes, ha="right",
                 va="bottom", fontsize=FS, bbox=dict(facecolor=PALETTE["white"], edgecolor="none", pad=1.0))
    return fig


# a low view, so the planes stand apart (chosen in review round 2; vertical scale x7)
VIEW = {"elev": 12, "azim": -62, "exaggeration": 7.0, "zoom": 1.12, "height_mm": 108,
        "rect": [0.025, -0.01, 0.975, 1.1]}
# the coast from above, so the land and sea read as a map; the ionosphere is drawn higher to clear it
COAST_VIEW = {"elev": 30, "azim": -64, "exaggeration": 5.0, "zoom": 0.98, "height_mm": 150, "ion_height_km": 320.0,
              "rect": [0.075, 0.03, 0.925, 1.07]}


def save_checked(fig, name: str) -> list[Path]:
    problems = check_print_legibility(fig)
    if problems:
        raise SystemExit(f"{name}: " + "; ".join(problems))
    return save_figure(fig, OUT_DIR / name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docs", action="store_true", help="copy the figures to docs/figures")
    ap.add_argument("--reuse", action="store_true", help="read the coast FEM run from its cache")
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = compute(north=NORTH_3D)
    for z, psi in data["below"].items():
        west = westward_under_electrojet(data["east"], data["north"], psi)
        print(f"below z = {z / data['delta']:g} delta ({z / 1e3:.0f} km): {west / 1e3:+.1f} kA west under the "
              f"electrojet; largest |psi| {np.abs(psi).max() / 1e3:.1f} kA")
    written = []
    written += save_checked(fig_3d(data), "concept_3d")
    written += save_checked(fig_mirror(compute((0.0,))), "concept_mirror")
    coast = compute_coast(args.reuse)
    print(f"coast: {coast['n_unknowns']} unknowns, {coast['seconds']:.0f} s; the sea carries "
          f"{coast['sea_share']:.1%} of the return under the electrojet")
    for z, psi in coast["below"].items():
        west = westward_under_electrojet(coast["east"], coast["north"], psi)
        print(f"  below {z / 1e3:.0f} km: {coast['west'][z] / 1e3:+.1f} kA west under the electrojet "
              f"(from psi {west / 1e3:+.1f}); psi gives K_east to "
              f"{coast['psi_error'][z]:.1%} of the peak beyond 10 km of the steps")
    written += save_checked(fig_3d(coast, COAST_VIEW), "concept_3d_coast")
    for p in written:
        print(p.relative_to(PROJECT_ROOT))
    if args.docs:
        for name in ("3d", "mirror"):
            src = OUT_DIR / f"concept_{name}.png"
            shutil.copy2(src, DOCS_FIGURES / src.name)
            print("docs:", (DOCS_FIGURES / src.name).relative_to(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
