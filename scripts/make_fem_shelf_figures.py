"""Coupled 2.5-D FEM: a continental shelf under the finite electrojet (docs Section 7).

The shelf (fem2d.shelf_steps): 200 m of sea water (0.3 ohm m) for 100 km from the
coastline, a slope down to the 4 km ocean over the next 50 km (four steps, 4.3 degrees
on average), on the PV98 earth. Runs:

* positions: the coastline 300 km north of the electrojet (the electrojet over the deep
  ocean, 150 km beyond the foot of the slope), under it, and 300 km south of it (inland);
* a sweep of shelf width (0, 50, 100, 200 km; same slope) with the coastline under the
  electrojet, and the step coast of Section 5.8 as the reference.

Figures (``fem_shelf25d_*``):

* ``_maps``      depth-integrated current K for the three positions, with the bathymetry;
* ``_profiles``  the field at the top of the solid earth across the shelf, shelf vs step coast;
* ``_sections``  north-depth sections of Re J_east (midplane) and Re J_north (end);
* ``_depth``     where the current flows in depth across the coast (z50, z90 of |J|);
* ``_width``     the width sweep: the water's share of the return, the shelf-floor field,
                 the current crossing the coastline.

n_skin = 8 and at least two rows in the shelf water (ShelfModel.z_caps). About 20 minutes.

Run:  python scripts/make_fem_shelf_figures.py [--docs] [--reuse] [--only KEY ...]
"""

from __future__ import annotations

import argparse
import pickle
import shutil
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_fem_coast_figures import (  # noqa: E402
    ALONG,
    ARROW_STEP,
    DOCS_FIGURES,
    EARTH,
    K_LEVELS,
    MAP_EAST,
    MAP_NORTH,
    NEAR,
    OCEAN_COLOR,
    OUT_DIR,
    PROJECT_ROOT,
    H,
    I0,
    L,
    T,
    _split,
    save_checked,
)
from make_fem_seafloor_figures import (  # noqa: E402
    CACHE as SEAFLOOR_CACHE,
)
from make_fem_seafloor_figures import (  # noqa: E402
    DIVERGING,
    MV_KM,
    _padded,
    _symlog_levels,
    _tick_label,
)
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator  # noqa: E402

from electrojet_cim.plotting import (  # noqa: E402
    GROUND_CMAP,
    _direction_arrows,
    _draw_u_current,
    _map_axes,
    current_symbol,
)
from return_current.style import FONTS, PALETTE, apply_style, figure_size, panel_label  # noqa: E402

from electrojet_cim.depth import depth_quantiles, effective_skin_depth, semi_major  # noqa: E402
from electrojet_cim.local import water_depth  # noqa: E402
from electrojet_cim.plotting import DEFAULT_LAYERS  # noqa: E402
from induction_fem.fem2d import CoastModel, MeshSpec, ShelfModel, shelf_steps  # noqa: E402
from induction_fem.fem25d_coupled import u_current_coupled  # noqa: E402

CACHE = OUT_DIR / "fem_shelf25d_cache.pkl"
SPEC = MeshSpec(R=1e8, n_skin=8.0)
END = 0.5 * L
SECTIONS = (0.0, END)
PROFILE_X = 1000e3
SECTION_X, SECTION_Z, METRIC_Z = 600e3, 150e3, 3000e3
D_SHELF, SLOPE, D_OCEAN = 200.0, 50e3, 4e3
DSTAR = effective_skin_depth(DEFAULT_LAYERS, T)  # 113.5 km
WIDTH = 100e3
# (key, coastline x_c, shelf width or None for the step coast, label)
POSITIONS = (
    ("offshore", 300e3, WIDTH, "Electrojet over the deep ocean"),
    ("coast", 0.0, WIDTH, "Electrojet over the coast"),
    ("inland", -300e3, WIDTH, "Electrojet 300 km inland"),
)
SWEEP = (
    ("step", 0.0, None, "Step coast (no shelf)"),
    ("w0", 0.0, 0.0, "Slope only"),
    ("w50", 0.0, 50e3, "50 km shelf"),
    ("coast", 0.0, WIDTH, "100 km shelf"),
    ("w200", 0.0, 200e3, "200 km shelf"),
)
RUNS = {key: (xc, w, label) for key, xc, w, label in POSITIONS + SWEEP}
DEPTHS = (0.5 * D_SHELF, 0.5 * DSTAR, DSTAR)  # map slices: in the shelf water, at delta*/2 and delta*


def model_for(xc: float, width: float | None):
    if width is None:
        return CoastModel(EARTH, ocean_depth=D_OCEAN, coast_y=xc)
    return ShelfModel(EARTH, shelf_steps(D_SHELF, width, SLOPE, D_OCEAN), coast_y=xc)


def _north_grid(model) -> np.ndarray:
    """Map rows every 20 km, plus 2 km rows within 30 km of the coastline and every step edge."""
    fine = [yl + np.arange(-30e3, 30e3 + 1.0, 2e3) for yl in model.y_lines]
    return np.union1d(MAP_NORTH, np.concatenate(fine))


def _crop(sol, y: float, zmax: float) -> dict:
    i0, i1 = np.flatnonzero(sol.x <= -SECTION_X)[-1], np.flatnonzero(sol.x >= SECTION_X)[0]
    k0, k1 = np.flatnonzero(sol.z >= 0.0)[0], np.flatnonzero(sol.z >= zmax)[0]
    ex, ez = slice(i0, i1), slice(k0, k1)
    return {"x": sol.x[i0 : i1 + 1], "z": sol.z[k0 : k1 + 1], "E": sol.section(y)[:, ex, ez], "sigma": sol.sigma[ex, ez]}


def depth_metrics(s: dict, component: int | None) -> dict:
    """z50, z90 (m) of |J| per column of a section. ``component`` picks one
    component of J; None the semi-major axis of the horizontal current."""
    J = s["sigma"][None] * s["E"]
    a = semi_major(J[:2]) if component is None else np.abs(J[component])
    zc = 0.5 * (s["z"][1:] + s["z"][:-1])
    q = np.array([depth_quantiles(zc, col) if col.any() else (np.nan, np.nan) for col in a])
    return {"x": 0.5 * (s["x"][1:] + s["x"][:-1]), "z50": q[:, 0], "z90": q[:, 1]}


def summarize(sol, model) -> dict:
    north = _north_grid(model)
    dx = np.diff(sol.x)
    keep = np.abs(sol.xc) <= PROFILE_X
    out = {
        "north": north,
        "K": sol.sheet_current(north, MAP_EAST),
        "E_floor": sol.seafloor_field(north, MAP_EAST),
        "x_prof": sol.xc[keep],
        "E_prof": sol.seafloor_field(sol.xc[keep], np.array(SECTIONS)),
        "depth": sol.seafloor_depth[keep],
        "sections": {y: _crop(sol, y, SECTION_Z) for y in SECTIONS},
        "slices": {d: (sol.slice_depth(d), sol.depth_slice(d, north, MAP_EAST, current=True)) for d in DEPTHS},
        "info": dict(sol.info, n=sol.n_unknowns, n_k=sol.ks.size),
        "y_lines": list(model.y_lines),
    }
    deep = {y: _crop(sol, y, METRIC_Z) for y in SECTIONS}
    out["metrics"] = {0.0: depth_metrics(deep[0.0], 1), END: depth_metrics(deep[END], None)}
    out["x_mid"], out["K_mid"] = sol.midplane_current()
    near = np.abs(out["x_mid"]) <= NEAR
    out["R_minus"], out["R_plus"] = _split(out["K_mid"], dx, near)
    _, K_ocean = sol.midplane_current("ocean")
    out["ocean_minus"], out["ocean_plus"] = _split(K_ocean, dx, near)
    out["within"] = {W: complex(sol.current_within(np.array([W]))[0]) for W in (150e3, 300e3)}
    out["within_ocean"] = {W: complex(sol.current_within(np.array([W]), region="ocean")[0]) for W in (150e3, 300e3)}
    out["K_coast"] = sol.coast_current(ALONG)
    out["crossing"] = complex(np.trapezoid(out["K_coast"], ALONG) / I0)
    return out


def compute(keys) -> dict:
    data = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    for key in keys:
        xc, width, label = RUNS[key]
        model = model_for(xc, width)
        t0 = time.perf_counter()
        sol = u_current_coupled(model, T, I0, L, H, spec=SPEC, sections=SECTIONS, depths=DEPTHS)
        data[key] = summarize(sol, model)
        i = sol.info
        print(f"{key} ({label}): {sol.ks.size} wavenumbers x {sol.n_unknowns} unknowns in {i['seconds']:.0f} s "
              f"(max residual {i['max_residual']:.0e}; {time.perf_counter() - t0:.0f} s with summaries)", flush=True)
        CACHE.write_bytes(pickle.dumps(data))  # after every run: a long job can be resumed
    return data


# ------------------------------------------------------------------- figures
NORTH_KM = "North, x (km)"
FS = FONTS["annotation_pt"]
SHELF_TINT, DEEP_TINT = 0.10, 0.22  # ocean shading: shelf water and deep water


def _edges(xc: float, width: float | None) -> dict:
    """North positions (km) of the coastline, the shelf edge and the foot of the slope."""
    if width is None:
        return {"coastline": xc / 1e3}
    return {"coastline": xc / 1e3, "shelf edge": (xc - width) / 1e3, "foot of slope": (xc - width - SLOPE) / 1e3}


EDGE_STYLE = {"coastline": "-", "shelf edge": (0, (4, 2)), "foot of slope": (0, (1, 1.5))}


def _step_coast_reference() -> dict | None:
    """The step coast of Section 5.9 (same mesh controls) at the three positions, if its cache exists."""
    if not SEAFLOOR_CACHE.exists():
        return None
    return pickle.loads(SEAFLOOR_CACHE.read_bytes())


def report(data: dict) -> None:
    """Numbers quoted in docs Section 7 (I0 = 1 MA; currents / I0; fields in mV/km)."""
    print(f"delta* (PV98, {T:.0f} s) = {DSTAR / 1e3:.1f} km")
    for key in RUNS:
        if key not in data:
            continue
        d, (xc, width, label) = data[key], RUNS[key]
        w = {W: data[key]["within"][W].real for W in (150e3, 300e3)}
        wo = {W: data[key]["within_ocean"][W].real for W in (150e3, 300e3)}
        print(f"{key} ({label}; {d['info']['n']} unknowns x {d['info']['n_k']} wavenumbers, "
              f"{d['info']['seconds']:.0f} s, residual {d['info']['max_residual']:.0e}):")
        print(f"  midplane within 1000 km: return {d['R_minus']:+.3f} (water {d['ocean_minus']:+.3f}), "
              f"forward {d['R_plus']:+.3f} (water {d['ocean_plus']:+.3f}); within 150 / 300 km "
              f"{w[150e3]:+.3f} / {w[300e3]:+.3f} (water {wo[150e3]:+.3f} / {wo[300e3]:+.3f})")
        print(f"  crossing the coastline (east half): {d['crossing'].real:+.4f} I0; "
              f"max |Re K_north| there {np.abs(d['K_coast'].real).max():.3f} A/m")
        size = MV_KM * semi_major(d["E_floor"])
        depth = _water_depth_rows(d["north"], xc, width)
        for name, rows in _zones(d["north"], xc, width, depth).items():
            if rows.any():
                print(f"  largest |E_h| over a cycle at the top of the solid earth, {name}: {size[rows].max():.0f}")
        m0 = d["metrics"][0.0]
        spots = [("land, 300 km from the coastline", xc + 300e3),
                 ("deep ocean, 300 km beyond the slope", xc - 300e3 - (width or 0.0) - SLOPE)]
        if width:
            spots.insert(0, ("mid-shelf", xc - 0.5 * width))
        for where, x0 in spots:
            i = int(np.argmin(np.abs(m0["x"] - x0)))
            print(f"  midplane depth of |J_east| at {where} (x = {m0['x'][i] / 1e3:.0f} km): z50 "
                  f"{m0['z50'][i] / 1e3:.2f} km, z90 {m0['z90'][i] / 1e3:.1f} km")


def _water_depth_rows(north: np.ndarray, xc: float, width: float | None) -> np.ndarray:
    return water_depth(model_for(xc, width), north)


def _zones(north, xc, width, depth) -> dict:
    """Map rows on the shelf, slope, deep ocean and land, beyond 2 km of any step."""
    edges = np.array(model_for(xc, width).y_lines)
    clear = np.min(np.abs(north[:, None] - edges[None]), axis=1) > 2e3
    out = {"land": (depth == 0) & clear, "deep ocean": (depth == D_OCEAN) & clear}
    if width is not None:
        out["shelf"] = (depth == D_SHELF) & clear
        out["slope"] = (depth > D_SHELF) & (depth < D_OCEAN) & clear
    return out


def _draw_edges(ax, xc, width, horizontal: bool, color, lw=0.9, label=False) -> None:
    for name, v in _edges(xc, width).items():
        kw = dict(color=color, linewidth=lw, linestyle=EDGE_STYLE[name], zorder=2.5)
        (ax.axhline if horizontal else ax.axvline)(v, **kw, label=name if label else None)


def fig_maps(data: dict):
    """(a-c) Re K under the electrojet for three shelf positions; (d) the bathymetry."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=figure_size("double", 118), layout="constrained")
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=2.0 / 72, wspace=0.03, hspace=0.05)
    cs = None
    for ax, (key, xc, width, title), letter in zip(axes.ravel()[:3], POSITIONS, "abc", strict=True):
        d = data[key]
        Kn, Ke = d["K"][0].real, d["K"][1].real
        Hk, Vk = np.meshgrid(MAP_EAST / 1e3, d["north"] / 1e3)
        cs = ax.contourf(Hk, Vk, np.hypot(Kn, Ke), levels=K_LEVELS, cmap=GROUND_CMAP, extend="max", zorder=0)
        cs.set_rasterized(True)
        rows = np.flatnonzero(np.isin(d["north"], MAP_NORTH))[ARROW_STEP // 2 :: ARROW_STEP]
        cols = np.arange(ARROW_STEP // 2, MAP_EAST.size, ARROW_STEP)
        sl = np.ix_(rows, cols)
        _direction_arrows(ax, Hk[sl], Vk[sl], Ke[sl], Kn[sl], ARROW_STEP * 20.0)
        _draw_u_current(ax, L / 1e3)
        _draw_edges(ax, xc, width, True, PALETTE["white"])
        ax.text(1470, xc / 1e3 + 25, "land", color=PALETTE["white"], fontsize=FS, ha="right", va="bottom", zorder=5)
        _map_axes(ax, title, hstep=500.0, vstep=500.0)
        ax.set_xlim(-1500, 1500)
        ax.set_ylim(-1000, 1000)
        panel_label(ax, letter)
    for ax in (axes[0, 1],):
        ax.set_ylabel("")
    axes[0, 0].set_xlabel("")
    axes[0, 1].set_xlabel("")
    cb = fig.colorbar(cs, ax=axes[:, 1], shrink=0.75, pad=0.01, aspect=30)
    cb.set_label(r"|Re $K$| (A m$^{-1}$)")
    cb.outline.set_linewidth(0.5)
    # (d) bathymetry against distance from the coastline, and where each panel's electrojet is
    ax = axes[1, 1]
    off = np.linspace(-400e3, 400e3, 4001)  # north relative to the coastline
    depth = model_for(0.0, WIDTH).water_depth(off)
    ax.fill_between(off / 1e3, 0, depth, step="mid", color=OCEAN_COLOR, alpha=DEEP_TINT, linewidth=0)
    ax.plot(off / 1e3, depth, color=OCEAN_COLOR, linewidth=1.0, drawstyle="steps-mid")
    _draw_edges(ax, 0.0, WIDTH, False, PALETTE["ink_secondary"], lw=0.6, label=True)
    for (key, xc, _, _), letter in zip(POSITIONS, "abc", strict=True):
        ax.plot([-xc / 1e3], [-250], marker="v", color="#D0582F", markersize=5, clip_on=False, linestyle="none")
        ax.text(-xc / 1e3, -650, f"({letter})", ha="center", va="bottom", fontsize=FS)
    ax.set_ylim(4600, -900)
    ax.set_xlim(-400, 400)
    ax.set_xlabel("North of the coastline (km)")
    ax.set_ylabel("Water depth (m)")
    ax.yaxis.set_major_locator(FixedLocator([0, 1000, 2000, 3000, 4000]))
    ax.text(0.98, 0.05, "▼ electrojet in (a), (b), (c)", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=FS, color=PALETTE["ink_secondary"])
    ax.text(-290, 3700, "deep ocean, 4 km", ha="center", va="bottom", fontsize=FS, color=PALETTE["ink"])
    ax.text(-50, 380, "shelf,\n200 m", ha="center", va="top", fontsize=FS, color=PALETTE["ink"])
    ax.text(200, 380, "land", ha="center", va="top", fontsize=FS, color=PALETTE["ink"])
    ax.legend(loc="center right", frameon=False, fontsize=FONTS["legend_pt"])
    panel_label(ax, "d")
    return fig


def _shade_water(ax, x_km, depth, lo, hi) -> None:
    """Tint the shelf and the deep ocean behind a profile."""
    for sel, alpha in ((depth == D_SHELF, SHELF_TINT), (depth > D_SHELF, DEEP_TINT)):
        ax.fill_between(x_km, lo, hi, where=sel, color=OCEAN_COLOR, alpha=alpha, linewidth=0, step="mid", zorder=0)


def fig_profiles(data: dict):
    """E at the top of the solid earth across the shelf: midplane E_east and E_north at the end."""
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=figure_size("double", 112), layout="constrained", sharex=True,
                             sharey=True)
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=2.0 / 72, wspace=0.04, hspace=0.06)
    ref = _step_coast_reference()
    lo, hi = 1.0, 1e4
    for col, (key, xc, width, title) in enumerate(POSITIONS):
        d = data[key]
        x = d["x_prof"] / 1e3
        clear = np.min(np.abs(d["x_prof"][:, None] - np.array(d["y_lines"])[None]), axis=1) > 2e3
        for row, (c, j) in enumerate(((1, 0), (0, 1))):
            ax = axes[row, col]
            _shade_water(ax, x, d["depth"], lo, hi)
            if ref is not None:
                r = ref[key]
                rc = np.abs(r["x_prof"] - xc) > 2e3
                ax.plot(r["x_prof"] / 1e3, np.where(rc, MV_KM * np.abs(r["E_prof"][c, :, j]), np.nan),
                        color=OCEAN_COLOR, linestyle=(0, (4, 2)), linewidth=1.0, label="step coast (Section 5.9)")
            ax.plot(x, np.where(clear, MV_KM * np.abs(d["E_prof"][c, :, j]), np.nan), color=PALETTE["ink"],
                    linewidth=1.2, label="100 km shelf")
            _draw_edges(ax, xc, width, False, PALETTE["ink_secondary"], lw=0.5)
            ax.set_yscale("log")
            ax.set_ylim(lo, hi)
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
            ax.set_xlim(-PROFILE_X / 1e3, PROFILE_X / 1e3)
            ax.xaxis.set_major_locator(FixedLocator([-1000, -500, 0, 500, 1000]))
            panel_label(ax, "abcdef"[3 * row + col])
        axes[0, col].set_title(title)
        axes[1, col].set_xlabel(NORTH_KM)
    axes[0, 0].set_ylabel(r"$|E_{\rm east}|$, midplane (mV km$^{-1}$)")
    axes[1, 0].set_ylabel(r"$|E_{\rm north}|$, $y$ = 500 km (mV km$^{-1}$)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside upper center", ncols=2, frameon=False, handlelength=2.6,
               columnspacing=2.0)
    return fig


def _sqrt_depth(ax, zmax_km: float, ticks) -> None:
    ax.set_yscale("function", functions=(lambda d: np.sqrt(np.maximum(d, 0.0)), np.square))
    ax.set_ylim(zmax_km, 0.0)
    ax.yaxis.set_major_locator(FixedLocator(ticks))


def fig_sections(data: dict):
    """North-depth sections: Re J_east on the midplane and Re J_north at the end, three positions."""
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=figure_size("double", 108), layout="constrained", sharex=True,
                             sharey=True)
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=1.5 / 72, wspace=0.03, hspace=0.04)
    rows = [(0.0, 1, r"Re $J_{\rm east}$, midplane ($y$ = 0)", 2e-3, 1e-7, (1e-3, 1e-5)),
            (END, 0, r"Re $J_{\rm north}$, end ($y$ = 500 km)", 2e-4, 1e-8, (1e-4, 1e-6))]
    for r, (y, c, rtitle, vmax, lin, ticks) in enumerate(rows):
        pc = None
        for col, (key, xc, width, title) in enumerate(POSITIONS):
            ax = axes[r, col]
            s = data[key]["sections"][y]
            F = (s["E"][c] * s["sigma"]).real
            xp, zp, Fp = _padded(s, F)
            norm = matplotlib.colors.SymLogNorm(linthresh=lin, linscale=0.25, vmin=-vmax, vmax=vmax, base=10)
            pc = ax.contourf(xp, zp, Fp.T, levels=_symlog_levels(vmax, lin), norm=norm, cmap=DIVERGING, extend="both")
            pc.set_rasterized(True)
            xs = np.linspace(-SECTION_X, SECTION_X, 4801)
            ax.plot(xs / 1e3, model_for(xc, width).water_depth(xs) / 1e3, color=PALETTE["ink"], linewidth=0.6,
                    drawstyle="steps-mid")
            for zi in (20.0, 50.0):
                ax.axhline(zi, color=PALETTE["ink_secondary"], linewidth=0.4, linestyle="--")
            ax.axhline(DSTAR / 1e3, color=PALETTE["ink_secondary"], linewidth=0.5, linestyle=(0, (1, 1.5)))
            current_symbol(ax, 0.0, 0.0, out_of_page=True, clip_on=False, zorder=6)
            _sqrt_depth(ax, SECTION_Z / 1e3, (0, 4, 20, 50, 100, 150))
            ax.set_xlim(-SECTION_X / 1e3, SECTION_X / 1e3)
            ax.xaxis.set_major_locator(FixedLocator([-600, -300, 0, 300, 600]))
            if r == 0:
                ax.set_title(title, pad=9)
            else:
                ax.set_xlabel(NORTH_KM)
            if col == 0:
                ax.set_ylabel(f"{rtitle}\nDepth (km)")
            panel_label(ax, "abcdef"[3 * r + col], y=1.06)
        cb = fig.colorbar(pc, ax=axes[r], shrink=0.9, aspect=14, pad=0.01)
        cb.set_label(r"A m$^{-2}$")
        cb.outline.set_linewidth(0.5)
        cb.set_ticks([-t for t in ticks] + [0.0] + list(ticks[::-1]))
        cb.ax.yaxis.set_major_formatter(FuncFormatter(_tick_label))
        cb.ax.minorticks_off()
    axes[0, 2].text(SECTION_X / 1e3 - 10, DSTAR / 1e3 * 0.92, r"$\delta^*$", ha="right", va="bottom", fontsize=FS,
                    color=PALETTE["ink_secondary"])
    return fig


def fig_depth(data: dict):
    """z50 and z90 of |J| across the coast (coastline under the electrojet): shelf vs step coast."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=figure_size("double", 70), layout="constrained", sharey=True)
    fig.get_layout_engine().set(w_pad=2.0 / 72, h_pad=2.0 / 72, wspace=0.05)
    for ax, y, title, letter in zip(axes, SECTIONS, (r"Midplane ($y$ = 0): $|J_{\rm east}|$",
                                                       r"End ($y$ = 500 km): $|\mathbf{J}_h|$"), "ab", strict=True):
        for key, color, ls, lab in (("step", OCEAN_COLOR, (0, (4, 2)), "step coast"),
                                    ("coast", PALETTE["ink"], "-", "100 km shelf")):
            m = data[key]["metrics"][y]
            edge = np.min(np.abs(m["x"][:, None] - np.array(data[key]["y_lines"])[None]), axis=1) <= 2e3
            m = {k: np.where(edge, np.nan, v) if k != "x" else v for k, v in m.items()}
            ax.plot(m["x"] / 1e3, m["z50"] / 1e3, color=color, linestyle=ls, linewidth=1.1, label=f"{lab}: $z_{{50}}$")
            ax.plot(m["x"] / 1e3, m["z90"] / 1e3, color=color, linestyle=ls, linewidth=0.6,
                    label=f"{lab}: $z_{{90}}$")
        xs = np.linspace(-SECTION_X, SECTION_X, 4801)
        wd = model_for(0.0, WIDTH).water_depth(xs) / 1e3
        ax.fill_between(xs / 1e3, 1e-3, np.maximum(wd, 1e-3), color=OCEAN_COLOR, alpha=DEEP_TINT, linewidth=0,
                        step="mid", label="sea water")
        ax.axhline(DSTAR / 1e3, color=PALETTE["reference"], linewidth=0.6, linestyle=(0, (1, 1.5)))
        ax.text(-590, DSTAR / 1e3 * 1.1, r"$\delta^*$ = %.0f km" % (DSTAR / 1e3), fontsize=FS,
                color=PALETTE["ink_secondary"], va="top")
        ax.axvline(0.0, color=PALETTE["ink_secondary"], linewidth=0.5)
        ax.set_yscale("log")
        ax.set_ylim(1500, 0.05)
        ax.set_xlim(-SECTION_X / 1e3, SECTION_X / 1e3)
        ax.xaxis.set_major_locator(FixedLocator([-600, -300, 0, 300, 600]))
        ax.set_xlabel(NORTH_KM + "; coastline at 0")
        ax.set_title(title)
        panel_label(ax, letter)
    axes[0].set_ylabel(r"$z_{50}$ (thick), $z_{90}$ (thin) (km)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=5, frameon=False, handlelength=2.4,
               columnspacing=1.4)
    return fig


def fig_width(data: dict):
    """Shelf-width sweep (coastline under the electrojet)."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=figure_size("double", 62), layout="constrained")
    fig.get_layout_engine().set(w_pad=2.0 / 72, h_pad=2.0 / 72, wspace=0.06)
    keys = [k for k, _, w, _ in SWEEP if w is not None]
    widths = np.array([RUNS[k][1] for k in keys]) / 1e3
    step = data["step"]
    ink, ref = PALETTE["ink"], dict(color=OCEAN_COLOR, linestyle=(0, (4, 2)), linewidth=0.9)
    mk = dict(marker="o", markersize=4, color=ink, linewidth=1.1)
    # (a) the water's share of the return current within 1000 km
    ax = axes[0]
    share = [data[k]["ocean_minus"] / data[k]["R_minus"] for k in keys]
    ax.plot(widths, 100 * np.array(share), **mk, label="shelf")
    ax.axhline(100 * step["ocean_minus"] / step["R_minus"], **ref, label="step coast")
    ax.set_ylabel("Sea's share of the return (%)")
    ax.set_ylim(0, 80)
    # (b) the largest field at the top of the solid earth, by zone
    ax = axes[1]
    for zone, st in (("shelf", dict(marker="o")), ("slope", dict(marker="s")), ("land", dict(marker="^"))):
        vals = []
        for k in keys:
            xc, w, _ = RUNS[k]
            d = data[k]
            rows = _zones(d["north"], xc, w, _water_depth_rows(d["north"], xc, w)).get(zone)
            size = MV_KM * semi_major(d["E_floor"])
            vals.append(size[rows].max() if rows is not None and rows.any() else np.nan)
        ax.plot(widths, vals, color=ink, linewidth=1.0, markersize=4, **st, label=zone)
    rows = _zones(step["north"], 0.0, None, _water_depth_rows(step["north"], 0.0, None))
    size = MV_KM * semi_major(step["E_floor"])
    ax.axhline(size[rows["land"]].max(), **ref, label="land, step coast")
    ax.set_ylabel(r"Largest $|\mathbf{E}_h|$ (mV km$^{-1}$)")
    ax.legend(loc="lower left", frameon=False, fontsize=FONTS["legend_pt"])
    # (c) current crossing the coastline (east half)
    ax = axes[2]
    ax.plot(widths, [-data[k]["crossing"].real for k in keys], **mk)
    ax.axhline(-step["crossing"].real, **ref)
    ax.set_ylabel(r"Current from land into the sea, $y > 0$ ($I_0$)")
    for ax, letter in zip(axes, "abc", strict=True):
        ax.set_xlabel("Shelf width (km)")
        ax.set_xticks(widths)
        panel_label(ax, letter)
    axes[0].legend(loc="lower right", frameon=False, fontsize=FONTS["legend_pt"])
    return fig


FIGURES = [("fem_shelf25d_maps", fig_maps), ("fem_shelf25d_profiles", fig_profiles),
           ("fem_shelf25d_sections", fig_sections), ("fem_shelf25d_depth", fig_depth),
           ("fem_shelf25d_width", fig_width)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--docs", action="store_true", help=f"also copy the PNGs to {DOCS_FIGURES}")
    ap.add_argument("--reuse", action="store_true", help=f"plot from {CACHE.name}, computing only missing runs")
    ap.add_argument("--only", nargs="*", default=None, help=f"compute only these runs ({', '.join(RUNS)})")
    ap.add_argument("--no-figures", action="store_true", help="compute and cache only")
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    have = pickle.loads(CACHE.read_bytes()) if (args.reuse and CACHE.exists()) else {}
    keys = args.only if args.only is not None else [k for k in RUNS if k not in have]
    if not args.reuse and args.only is None and CACHE.exists():
        CACHE.unlink()
    data = compute(keys) if keys else have
    if args.no_figures:
        return 0
    report(data)
    pngs = [save_checked(fig(data), name) for name, fig in FIGURES]
    for png in pngs:
        print(f"wrote {png.relative_to(PROJECT_ROOT)}")
        if args.docs:
            shutil.copy2(png, DOCS_FIGURES / png.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
