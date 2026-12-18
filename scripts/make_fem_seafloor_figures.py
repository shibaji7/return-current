"""Coupled 2.5-D FEM: the electric field at the sea floor and below it (docs Section 5.9).

* ``fem_seafloor25d_maps``      the largest horizontal E over a cycle at the top of the
  solid earth (the sea floor under the ocean, the ground surface on land) under the
  1000 km electrojet: no coast, and the electrojet 300 km offshore, over the coast and
  300 km inland.
* ``fem_seafloor25d_profiles``  the same field across the coast: E_east on the
  electrojet's midplane for the finite (2.5-D) and the infinite (2-D) electrojet, and
  E_north at the electrojet's end.
* ``fem_seafloor25d_sections``  north-depth sections through the coast: Re J_east on the
  midplane; Re J_north and Re E_north at the electrojet's end, where current crosses the
  coast.

Source, earth and coast as in ``make_fem_coast_figures.py`` (Section 5.8). The mesh has
twice the elements per skin depth (n_skin = 8), so the 4 km ocean holds six element
rows: with three, E_east at the sea floor is 1 % out. About 5 minutes.

Run:  python scripts/make_fem_seafloor_figures.py [--docs] [--reuse]
"""

from __future__ import annotations

import argparse
import pickle
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, SymLogNorm  # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_fem_coast_figures import (  # noqa: E402
    ARROW_STEP,
    COASTS,
    DOCS_FIGURES,
    EARTH,
    MAP_EAST,
    MAP_NORTH,
    OCEAN_COLOR,
    OUT_DIR,
    PROJECT_ROOT,
    H,
    I0,
    L,
    T,
    _north_grid,
    save_checked,
)

from electrojet_cim.plotting import GROUND_CMAP, SOURCE_COLOR, _draw_u_current, _map_axes, current_symbol  # noqa: E402
from induction_fem.fem2d import CoastModel, LayeredModel, MeshSpec, solve_line_current  # noqa: E402
from induction_fem.fem25d_coupled import line_seafloor, u_current_coupled  # noqa: E402
from induction_fem.reference import LineSource  # noqa: E402
from return_current.style import FONTS, PALETTE, apply_style, figure_size, panel_label  # noqa: E402

CACHE = OUT_DIR / "fem_seafloor25d_cache.pkl"
SPEC = MeshSpec(R=1e8, n_skin=8.0)
END = 0.5 * L  # the electrojet's east end
SECTIONS = (0.0, END)
PROFILE_X = 1000e3  # profiles across the coast within |x| <= 1000 km
SECTION_X, SECTION_Z = 600e3, 150e3  # sections: |x| <= 600 km, 0-150 km deep
E_LEVELS = np.array([5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000.0])  # mV/km
DEPTH_TICKS = (0, 4, 20, 50, 100, 150)  # km: sea floor, layer interfaces
MV_KM = 1e6  # V/m -> mV/km
# two hues through a neutral grey: westward / southward (blue) and eastward / northward (red)
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#123F6E", "#5B8DBF", "#E6E6E6", "#D9835E", "#9E2F17"])
CASES = [("layered", None, "No coast (PV98)")] + [(k, xc, lab) for k, xc, lab, _ in COASTS]


# ------------------------------------------------------------------- compute
def _crop_section(sol, y: float) -> dict:
    """E (3, n_x, n_z) on the elements covering |x| <= SECTION_X, 0 <= z <= SECTION_Z, with their edges."""
    i0, i1 = np.flatnonzero(sol.x <= -SECTION_X)[-1], np.flatnonzero(sol.x >= SECTION_X)[0]
    k0, k1 = np.flatnonzero(sol.z >= 0.0)[0], np.flatnonzero(sol.z >= SECTION_Z)[0]
    ex, ez = slice(i0, i1), slice(k0, k1)
    return {"x": sol.x[i0 : i1 + 1], "z": sol.z[k0 : k1 + 1], "E": sol.section(y)[:, ex, ez], "sigma": sol.sigma[ex, ez]}


def summarize(sol, xc: float | None) -> dict:
    north = _north_grid(xc)
    keep = np.abs(sol.xc) <= PROFILE_X
    return {
        "north": north,
        "E_map": sol.seafloor_field(north, MAP_EAST),  # (2, n_north, n_east)
        "x_prof": sol.xc[keep],
        "E_prof": sol.seafloor_field(sol.xc[keep], np.array(SECTIONS)),  # (2, n_x, [midplane, end])
        "depth": sol.seafloor_depth[keep],
        "sections": {y: _crop_section(sol, y) for y in SECTIONS},
        "info": dict(sol.info, n=sol.n_unknowns),
    }


def compute() -> dict:
    data: dict = {}
    for key, xc, _ in CASES:
        model = LayeredModel(EARTH) if xc is None else CoastModel(EARTH, coast_y=xc)
        sol = u_current_coupled(model, T, I0, L, H, spec=SPEC, sections=SECTIONS)
        data[key] = summarize(sol, xc)
        line = solve_line_current(model, T, LineSource(h=H, I=I0), SPEC)  # the infinite electrojet (2-D)
        x2, E2 = line_seafloor(line)
        keep = np.abs(x2) <= PROFILE_X
        data[key]["line"] = (x2[keep], E2[keep])
        i = sol.info
        print(f"{key}: {sol.ks.size} wavenumbers x {sol.n_unknowns} unknowns in {i['seconds']:.0f} s "
              f"(max residual {i['max_residual']:.0e})")
    return data


def _largest(E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The largest horizontal field over a cycle of E (2, ...) complex: its size and its
    direction (2, ...), max over t of |Re(E exp(i w t))| (the polarization ellipse's semi-major axis)."""
    phi = np.linspace(0.0, np.pi, 90, endpoint=False)
    Et = E.real[..., None] * np.cos(phi) - E.imag[..., None] * np.sin(phi)
    size = np.hypot(Et[0], Et[1])
    k = size.argmax(axis=-1)[..., None]
    pick = lambda a: np.take_along_axis(a, k, axis=-1)[..., 0]  # noqa: E731
    return pick(size), np.stack([pick(Et[0]), pick(Et[1])])


def _at(x: np.ndarray, f: np.ndarray, x0: float) -> float:
    return float(MV_KM * np.abs(np.interp(x0, x, f.real) + 1j * np.interp(x0, x, f.imag)))


def report(data: dict) -> None:
    """The numbers quoted in docs Section 5.9: |E| (mV/km, I0 = 1 MA) at the top of the solid earth.
    The sea-floor column at the foot of the coast wall is singular (it changes with the mesh), so
    values are taken at fixed distances from the coast and maxima beyond 2 km of it."""
    lay = data["layered"]
    x0 = lay["x_prof"]
    print(f"no coast: midplane |E_east| at x = 0 {_at(x0, lay['E_prof'][1, :, 0], 0.0):.0f} "
          f"(infinite electrojet {_at(lay['line'][0], lay['line'][1], 0.0):.0f}); "
          f"map max {MV_KM * _largest(lay['E_map'])[0].max():.0f}; {lay['info']['n']} unknowns")
    for key, xc, label, _ in COASTS:
        d = data[key]
        x, (xl, El) = d["x_prof"], d["line"]
        mid, end = d["E_prof"][1, :, 0], d["E_prof"][0, :, 1]
        sea, land = x < xc - 2e3, x > xc + 2e3
        print(f"{label} ({d['info']['n']} unknowns, {d['info']['seconds']:.0f} s):")
        print(f"  midplane |E_east| at x = 0: {_at(x, mid, 0.0):.0f} (no coast {_at(x0, lay['E_prof'][1, :, 0], 0.0):.0f}, "
              f"infinite {_at(xl, El, 0.0):.0f}); max on the sea floor {MV_KM * np.abs(mid[sea]).max():.0f} "
              f"(infinite {MV_KM * np.abs(El[xl < xc - 2e3]).max():.0f}), on land {MV_KM * np.abs(mid[land]).max():.0f} "
              f"(infinite {MV_KM * np.abs(El[xl > xc + 2e3]).max():.0f}); at the coast sea {_at(x, mid, xc - 1e3):.0f} / "
              f"land {_at(x, mid, xc + 1e3):.0f}")
        print("  end |E_north| on land, at 2 / 10 / 50 km from the coast: "
              + " / ".join(f"{_at(x, end, xc + s):.0f}" for s in (2e3, 10e3, 50e3))
              + " (no coast " + " / ".join(f"{_at(x0, lay['E_prof'][0, :, 1], xc + s):.0f}" for s in (2e3, 10e3, 50e3))
              + f"); on the sea floor beyond 2 km, max {MV_KM * np.abs(end[sea]).max():.0f}")


# ------------------------------------------------------------------- figures
def _axis_segments(ax, X, Y, U, V, spacing: float) -> None:
    """Headless, centred direction segments (white, dark outline): the field's axis, sign-free."""
    n = np.hypot(U, V)
    keep = n > 0
    u, v = np.divide(U, n, where=keep, out=np.zeros_like(U)), np.divide(V, n, where=keep, out=np.zeros_like(V))
    s = 0.8 * spacing
    ax.quiver(X[keep], Y[keep], u[keep] * s, v[keep] * s, angles="xy", scale_units="xy", scale=1.0, units="xy",
              width=0.09 * spacing, headwidth=0.0, headlength=0.0, headaxislength=0.0, pivot="mid",
              color=PALETTE["white"], edgecolor=PALETTE["ink"], linewidth=0.3, zorder=3)


def _coastline(ax, xc: float, fs: float) -> None:
    ax.axhline(xc / 1e3, color=PALETTE["white"], linewidth=1.0, zorder=2)
    ax.text(1470, xc / 1e3 - 25, "ocean", color=PALETTE["white"], fontsize=fs, ha="right", va="top", zorder=5)
    ax.text(1470, xc / 1e3 + 25, "land", color=PALETTE["white"], fontsize=fs, ha="right", va="bottom", zorder=5)


def fig_maps(data: dict):
    """Largest horizontal E over a cycle at the sea floor or ground surface."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=figure_size("double", 118), layout="constrained")
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=2.0 / 72, wspace=0.03, hspace=0.05)
    fs = FONTS["annotation_pt"]
    cs = None
    for ax, (key, xc, title), letter in zip(axes.ravel(), CASES, "abcd", strict=True):
        d = data[key]
        size, axis = _largest(d["E_map"])
        Hk, Vk = np.meshgrid(MAP_EAST / 1e3, d["north"] / 1e3)
        cs = ax.contourf(Hk, Vk, MV_KM * size, levels=E_LEVELS, norm=LogNorm(), cmap=GROUND_CMAP, extend="both",
                         zorder=0)
        rows = np.flatnonzero(np.isin(d["north"], MAP_NORTH))[ARROW_STEP // 2 :: ARROW_STEP]
        cols = np.arange(ARROW_STEP // 2, MAP_EAST.size, ARROW_STEP)
        sl = np.ix_(rows, cols)
        _axis_segments(ax, Hk[sl], Vk[sl], axis[1][sl], axis[0][sl], ARROW_STEP * 20.0)
        _draw_u_current(ax, L / 1e3)
        _map_axes(ax, title, hstep=500.0, vstep=500.0)
        ax.set_xlim(-1500, 1500)
        ax.set_ylim(-1000, 1000)
        if xc is not None:
            _coastline(ax, xc, fs)
        panel_label(ax, letter)
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    for ax in axes[0]:
        ax.set_xlabel("")
    cb = fig.colorbar(cs, ax=axes, shrink=0.75, pad=0.01, aspect=30, ticks=E_LEVELS)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    cb.ax.yaxis.set_minor_formatter(NullFormatter())
    cb.set_label(r"Largest $|\mathbf{E}_h|$ over a cycle (mV km$^{-1}$)")
    cb.outline.set_linewidth(0.5)
    return fig


def _sea_land(ax, xc: float, top: float, fs: float) -> None:
    """Shade the ocean side, mark the coastline and label both sides."""
    ax.axvspan(-PROFILE_X / 1e3, xc / 1e3, color=OCEAN_COLOR, alpha=0.08, linewidth=0, zorder=0)
    ax.axvline(xc / 1e3, color=PALETTE["ink_secondary"], linewidth=0.6, linestyle=":", zorder=1)
    ax.text(xc / 1e3 - 15, top, "ocean", fontsize=fs, ha="right", va="top", color=PALETTE["ink_secondary"])
    ax.text(xc / 1e3 + 15, top, "land", fontsize=fs, ha="left", va="top", color=PALETTE["ink_secondary"])


def fig_profiles(data: dict):
    """Seafloor E across the coast: E_east on the midplane (finite vs infinite) and E_north at the end."""
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=figure_size("double", 112), layout="constrained", sharex=True, sharey=True)
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=2.0 / 72, wspace=0.04, hspace=0.06)
    fs = FONTS["annotation_pt"]
    ink, ref = PALETTE["ink"], PALETTE["reference"]
    lay = data["layered"]
    ylims = ((1.0, 1e4), (1.0, 1e4))
    for col, (key, xc, title, _) in enumerate(COASTS):
        d = data[key]
        x, x0 = d["x_prof"] / 1e3, lay["x_prof"] / 1e3
        top, bot = axes[0, col], axes[1, col]
        top.plot(x0, MV_KM * np.abs(lay["E_prof"][1, :, 0]), color=ref, linestyle=":", linewidth=1.1,
                 label="finite electrojet, no coast")
        top.plot(d["line"][0] / 1e3, MV_KM * np.abs(d["line"][1]), color=OCEAN_COLOR, linestyle="--", linewidth=1.0,
                 label="infinite electrojet (2-D)")
        top.plot(x, MV_KM * np.abs(d["E_prof"][1, :, 0]), color=ink, linewidth=1.2, label="finite electrojet (2.5-D)")
        bot.plot(x0, MV_KM * np.abs(lay["E_prof"][0, :, 1]), color=ref, linestyle=":", linewidth=1.1)
        bot.plot(x, MV_KM * np.abs(d["E_prof"][0, :, 1]), color=ink, linewidth=1.2)
        top.set_title(title)
        for ax, (lo, hi) in zip((top, bot), ylims, strict=True):
            ax.set_yscale("log")
            ax.set_ylim(lo, hi)
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
            _sea_land(ax, xc, 0.93 * hi, fs)
            ax.set_xlim(-PROFILE_X / 1e3, PROFILE_X / 1e3)
            ax.xaxis.set_major_locator(FixedLocator([-1000, -500, 0, 500, 1000]))
        bot.set_xlabel(NORTH_KM)
        panel_label(top, "abc"[col])
        panel_label(bot, "def"[col])
    axes[0, 0].set_ylabel(r"$|E_{\rm east}|$, midplane (mV km$^{-1}$)")
    axes[1, 0].set_ylabel(r"$|E_{\rm north}|$, $y$ = 500 km (mV km$^{-1}$)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [2, 1, 0]  # finite (2.5-D), infinite (2-D), finite without the coast
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside upper center", ncols=3,
               frameon=False, handlelength=2.6, columnspacing=2.0)
    return fig


NORTH_KM = "North, x (km)"


def _sqrt_depth(ax) -> None:
    ax.set_yscale("function", functions=(lambda d: np.sqrt(np.maximum(d, 0.0)), np.square))
    ax.set_ylim(SECTION_Z / 1e3, 0.0)
    ax.yaxis.set_major_locator(FixedLocator(DEPTH_TICKS))


def _symlog_levels(vmax: float, linthresh: float, per_decade: int = 4) -> np.ndarray:
    pos = 10.0 ** np.arange(np.log10(linthresh), np.log10(vmax) + 1e-9, 1.0 / per_decade)
    pos = np.unique(np.append(pos, vmax))
    return np.concatenate([-pos[::-1], pos])


def _padded(s: dict, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Element-centre values, repeated onto the section's edges so contours reach them."""
    x, z = s["x"], s["z"]
    xp = np.concatenate([x[:1], 0.5 * (x[1:] + x[:-1]), x[-1:]])
    zp = np.concatenate([z[:1], 0.5 * (z[1:] + z[:-1]), z[-1:]])
    return xp / 1e3, zp / 1e3, np.pad(F, 1, mode="edge")


def _tick_label(v: float, _pos=None) -> str:
    if v == 0:
        return "0"
    sign = "\u2212" if v < 0 else ""
    return f"{sign}$10^{{{int(round(np.log10(abs(v))))}}}$"


def fig_sections(data: dict):
    """North-depth sections through the coast at the midplane and at the electrojet's end."""
    apply_style()
    fig, axes = plt.subplots(3, 3, figsize=figure_size("double", 150), layout="constrained", sharex=True, sharey=True)
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=1.5 / 72, wspace=0.03, hspace=0.03)
    fs = FONTS["annotation_pt"]
    # (section y, component, J or E, scale, title, colour-bar label, top of the scale, linear below, ticks)
    columns = [
        (0.0, 1, "J", 1.0, r"Re $J_{\rm east}$, midplane ($y$ = 0)", r"Re $J_{\rm east}$ (A m$^{-2}$)",
         2e-3, 1e-7, (1e-3, 1e-5)),
        (END, 0, "J", 1.0, r"Re $J_{\rm north}$, end ($y$ = 500 km)", r"Re $J_{\rm north}$ (A m$^{-2}$)",
         2e-4, 1e-8, (1e-4, 1e-6)),
        (END, 0, "E", MV_KM, r"Re $E_{\rm north}$, end ($y$ = 500 km)", r"Re $E_{\rm north}$ (mV km$^{-1}$)",
         2e3, 1e-1, (1e3, 1e1)),
    ]
    for row, (key, xc, title, _) in enumerate(COASTS):
        for col, (y, c, kind, scale, ctitle, clabel, vmax, lin, ticks) in enumerate(columns):
            ax = axes[row, col]
            s = data[key]["sections"][y]
            F = (s["E"][c] * (s["sigma"] if kind == "J" else 1.0) * scale).real
            xp, zp, Fp = _padded(s, F)
            norm = SymLogNorm(linthresh=lin, linscale=0.25, vmin=-vmax, vmax=vmax, base=10)
            pc = ax.contourf(xp, zp, Fp.T, levels=_symlog_levels(vmax, lin), norm=norm, cmap=DIVERGING,
                             extend="both")
            pc.set_rasterized(True)
            ax.plot([-SECTION_X / 1e3, xc / 1e3, xc / 1e3], [4.0, 4.0, 0.0], color=PALETTE["ink"], linewidth=0.6)
            for zi in (20.0, 50.0):
                ax.axhline(zi, color=PALETTE["ink_secondary"], linewidth=0.4, linestyle="--")
            current_symbol(ax, 0.0, 0.0, out_of_page=True, clip_on=False, zorder=6)  # eastward electrojet: north right, depth down
            _sqrt_depth(ax)
            ax.set_xlim(-SECTION_X / 1e3, SECTION_X / 1e3)
            ax.xaxis.set_major_locator(FixedLocator([-600, -300, 0, 300, 600]))
            ax.text(0.03, 0.04, title.replace("Electrojet ", ""), transform=ax.transAxes, fontsize=fs, ha="left",
                    va="bottom", bbox=dict(facecolor=PALETTE["white"], edgecolor="none", alpha=0.85, pad=1.2))
            if row == 0:
                ax.set_title(ctitle, pad=9)
            if row == 2:
                ax.set_xlabel(NORTH_KM)
                cb = fig.colorbar(pc, ax=axes[:, col], orientation="horizontal", shrink=0.95, aspect=22, pad=0.01)
                cb.set_label(clabel)
                cb.outline.set_linewidth(0.5)
                cb.set_ticks([-t for t in ticks] + [0.0] + list(ticks[::-1]))
                cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_tick_label))
                cb.ax.minorticks_off()
            if col == 0:
                ax.set_ylabel("Depth (km)")
            panel_label(ax, "abcdefghi"[3 * row + col], y=1.06)
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--docs", action="store_true", help=f"also copy the PNGs to {DOCS_FIGURES}")
    ap.add_argument("--reuse", action="store_true", help=f"plot from {CACHE.name} if it exists")
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.reuse and CACHE.exists():
        data = pickle.loads(CACHE.read_bytes())
    else:
        data = compute()
        CACHE.write_bytes(pickle.dumps(data))
    report(data)
    pngs = [save_checked(fig_maps(data), "fem_seafloor25d_maps"),
            save_checked(fig_profiles(data), "fem_seafloor25d_profiles"),
            save_checked(fig_sections(data), "fem_seafloor25d_sections")]
    for png in pngs:
        print(f"wrote {png.relative_to(PROJECT_ROOT)}")
        if args.docs:
            shutil.copy2(png, DOCS_FIGURES / png.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
