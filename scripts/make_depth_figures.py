"""How deep does the induced current go? Figures and table for docs/06.

* Fig. 6.1  Theory: decay and phase rates of a horizontal wavenumber k in a
            uniform earth, and the amplitude left when the phase reverses.
* Fig. 6.3  Maps of the induced current at z = 0, 0.5, 1 and 2 skin depths,
            uniform 100 ohm m and PV98 (delta* = 2 Re p).
* Fig. 6.4  (a, b) Vertical sections on the midplane; (c) |J| against depth at
            the centre; (d) the current beneath the electrojet is returned at
            the same depth by the side loops.
* Table 6.1 z50, z90 and the amplitude at the first phase reversal.

Exact layered-earth solution (electrojet_cim.spectral), PV98 source:
I0 = 1 MA, L = 1000 km, h = 110 km. Writes outputs/depth/; --docs copies the
figures (prefixed depth_) to docs/figures/.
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
from matplotlib.colors import LogNorm, SymLogNorm  # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator, MultipleLocator  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from electrojet_cim.depth import (  # noqa: E402
    current_profiles,
    k0_midplane_current,
    decay_and_phase_rates,
    depth_quantiles,
    effective_skin_depth,
    first_reversal,
    semi_major,
    skin_depth,
)
from electrojet_cim.fields import DEFAULT_GRID  # noqa: E402
from electrojet_cim.illustrate import map_window  # noqa: E402
from electrojet_cim.plotting import DEFAULT_LAYERS, GROUND_CMAP, _direction_arrows, _draw_u_current  # noqa: E402
from electrojet_cim.spectral import sheet_fields_at_depths, u_current_spectrum  # noqa: E402
from return_current.cases import get_case  # noqa: E402
from return_current.style import (  # noqa: E402
    FONTS,
    PALETTE,
    apply_style,
    check_print_legibility,
    figure_size,
    panel_label,
    save_figure,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "depth"
DOCS_FIGURES = PROJECT_ROOT / "docs" / "figures"
CACHE = OUT_DIR / "depth_cache.pkl"
I0, L, H = 1e6, 1e6, 110e3
T_MAIN, PERIODS = 300.0, (60.0, 300.0, 3600.0)
INF = float("inf")


def _two_layer(name: str):
    c = get_case(name)
    return [(c.rho1, INF)] if c.is_uniform else [(c.rho1, c.d), (c.rho2, INF)]


EARTHS = {
    "uniform 1": [(1.0, INF)],
    "uniform 10": [(10.0, INF)],
    "uniform 100": [(100.0, INF)],
    "uniform 1000": [(1000.0, INF)],
    "PV98": DEFAULT_LAYERS,
    "Case A": _two_layer("A"),
    "Case B": _two_layer("B"),
}
UNIFORM = ["uniform 1", "uniform 10", "uniform 100", "uniform 1000"]
POINTS = {"centre": (0.0, 0.0), "end": (0.0, 0.5 * L), "loop": (800e3, 0.0)}  # (north, east)
EAST, NORTH = 1500e3, 1000e3
MAP_DEPTHS = (0.0, 0.5, 1.0, 2.0)  # in delta (delta*)
FS = FONTS["annotation_pt"]
RHO_COLORS = ("#9DB9DD", "#5E8FCB", "#2A5DA3", "#0B2F5C")  # sequential: 1 -> 1000 ohm m


def scale(name: str, T: float) -> float:
    return effective_skin_depth(EARTHS[name], T)


def depth_grid(layers, T: float) -> np.ndarray:
    d = effective_skin_depth(layers, T)
    deepest = skin_depth(layers[-1][0], T)
    zmax = 6.0 * max(d, deepest)
    tops = np.concatenate([[0.0], np.cumsum([t for _, t in layers[:-1]])])
    inside = [np.linspace(a, b - 1.0, 25) for a, b in zip(tops[:-1], tops[1:], strict=True)]  # resolve thin layers
    z = np.concatenate([np.linspace(0.0, 4.0 * d, 160), np.geomspace(d / 50.0, zmax, 160), tops, *inside])
    return np.unique(z[z >= 0])


# ----------------------------------------------------------------------------- compute
def compute() -> dict:
    grid = DEFAULT_GRID
    jx, jy = u_current_spectrum(grid, I0, L)
    north = np.array([p[0] for p in POINTS.values()])
    east = np.array([p[1] for p in POINTS.values()])
    data: dict = {"profiles": {}, "maps": {}, "sections": {}, "running": {}}
    t0 = time.perf_counter()
    for name, layers in EARTHS.items():
        for T in PERIODS:
            z = depth_grid(layers, T)
            data["profiles"][name, T] = (z, current_profiles(grid, jx, jy, H, T, layers, z, north, east))
    print(f"profiles: {time.perf_counter() - t0:.0f} s")
    c = grid.sorted_coords()
    xs = np.linspace(-EAST, EAST, 151)
    for name in ("uniform 100", "PV98"):
        layers, d = EARTHS[name], scale(name, T_MAIN)
        maps = {}
        for f, sol in zip(MAP_DEPTHS, sheet_fields_at_depths(grid, jx, jy, H, T_MAIN, layers,
                                                            [f * d for f in MAP_DEPTHS]), strict=True):
            _, _, _, E = sol.on_grid()
            J = sol.sigma * E
            e_c, n_c, Jn = map_window(c, J[0], EAST, NORTH)
            Je = map_window(c, J[1], EAST, NORTH)[2]
            maps[f] = np.stack([Jn, Je])
        data["maps"][name] = (e_c, n_c, maps)
        zs = np.linspace(0.0, 3.0 * d, 61)
        sec = np.empty((zs.size, xs.size), dtype=complex)
        for i, sol in enumerate(sheet_fields_at_depths(grid, jx, jy, H, T_MAIN, layers, zs)):
            sec[i] = sol.sigma * sol.at_points(xs, np.zeros_like(xs), which="E")[1]
        data["sections"][name] = (xs, zs, sec)
    running(data)
    print(f"all: {time.perf_counter() - t0:.0f} s")
    return data


def running(data: dict) -> None:
    """J_east along the whole row y = 0 of the periodic grid (uniform 100 ohm m), for the
    running integral, with the uniform k = 0 term the periodic model adds (k0 / period)."""
    grid = DEFAULT_GRID
    jx, jy = u_current_spectrum(grid, I0, L)
    d = scale("uniform 100", T_MAIN)
    c = grid.sorted_coords()
    row = int(np.argmin(np.abs(c)))
    data["running"] = {}
    for f, sol in zip(MAP_DEPTHS, sheet_fields_at_depths(grid, jx, jy, H, T_MAIN, EARTHS["uniform 100"],
                                                        [f * d for f in MAP_DEPTHS]), strict=True):
        _, _, _, E = sol.on_grid()
        data["running"][f] = (c, sol.sigma * E[1][row], k0_midplane_current(sol) / grid.period)


def metrics(data: dict) -> list[dict]:
    rows = []
    for (name, T), (z, J) in data["profiles"].items():
        d = scale(name, T)
        row = {"earth": name, "T": T, "delta_km": d / 1e3}
        for k, key in enumerate(POINTS):
            a = semi_major(J[:, :, k].T)
            z50, z90 = depth_quantiles(z, a)
            rev = first_reversal(z, J[:, 1, k], ref="peak")
            zpk = z[int(np.argmax(np.abs(J[:, 1, k])))]
            row[key] = (z50 / d, z90 / d, None if rev is None else (rev[0] / d, rev[1]), zpk / d)
        rows.append(row)
    return rows


def table_markdown(rows: list[dict]) -> str:
    """Depths in units of delta (uniform) or delta* (layered)."""
    lines = ["| Earth | $T$ (s) | $\\delta$ or $\\delta^*$ (km) | centre: $z_{50}$, $z_{90}$ | centre: peak "
             "$\\lvert J_{\\rm east}\\rvert$ at | centre: first reversal at, $\\lvert J\\rvert$ there / peak | "
             "end: $z_{50}$, $z_{90}$ | loop: $z_{50}$, $z_{90}$ |",
             "|---|---|---|---|---|---|---|---|"]

    def pct(x: float) -> str:
        return f"{100 * x:.2g} %" if x >= 1e-4 else f"{100 * x:.1e} %"

    for r in rows:
        def zz(key):
            return f"{r[key][0]:.2f}, {r[key][1]:.2f}"
        rev = r["centre"][2]
        rv = "none" if rev is None else f"{rev[0]:.2f}, {pct(rev[1])}"
        lines.append(f"| {r['earth']} | {r['T']:.0f} | {r['delta_km']:.1f} | {zz('centre')} | {r['centre'][3]:.2f} | "
                     f"{rv} | {zz('end')} | {zz('loop')} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- figures
def fig_theory():
    """(a) decay rate a and phase rate b against k delta; (b) exp(-pi a/b)."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=figure_size("double", 62), layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.08)
    kd = np.logspace(-2, 1.5, 400)
    d1 = skin_depth(1.0, T_MAIN)  # a delta and b delta depend on k delta alone
    a, b = decay_and_phase_rates(kd / d1, 1.0, T_MAIN)
    a, b = a * d1, b * d1
    ax = axes[0]
    ax.loglog(kd, a, color=PALETTE["deep_blue"], label=r"decay rate $a\delta$")
    ax.loglog(kd, b, color=PALETTE["accent_red"], linestyle=(0, (4, 2)), label=r"phase rate $b\delta$")
    ax.axhline(1.0, color=PALETTE["reference"], linewidth=0.6, linestyle=(0, (1, 1.5)))
    ax.set_xlabel(r"Horizontal wavenumber $k\delta$")
    ax.set_ylabel(r"Rate $\times\,\delta$")
    ax.legend(loc="upper left", frameon=False)
    ax.text(0.03, 0.36, r"$ab = 1/\delta^2$ at every $k$", transform=ax.transAxes, ha="left", va="top", fontsize=FS)
    ax = axes[1]
    ax.loglog(kd, np.exp(-np.pi * a / b), color=PALETTE["ink"])
    ax.axhline(np.exp(-np.pi), color=PALETTE["reference"], linewidth=0.6, linestyle=(0, (1, 1.5)))
    ax.text(0.012, np.exp(-np.pi) / 2.2, r"plane wave: $e^{-\pi}$ = 4.3 %", fontsize=FS, va="top")
    for name, color in zip(UNIFORM, RHO_COLORS, strict=True):
        d = scale(name, T_MAIN)
        for k, marker in ((1.0 / H, "o"), (np.pi / L, "s")):
            ka = k * d
            aa, bb = decay_and_phase_rates(k, EARTHS[name][0][0], T_MAIN)
            ax.plot([ka], [np.exp(-np.pi * aa / bb)], marker=marker, color=color, markersize=4.5,
                    markeredgecolor=PALETTE["ink"], markeredgewidth=0.4, linestyle="none", zorder=3)
    handles = [plt.Line2D([], [], marker="o", color=c, linestyle="none", markersize=4.5, markeredgecolor=PALETTE["ink"],
                          markeredgewidth=0.4) for c in RHO_COLORS]
    labels = [rf"{n.split()[1]} $\Omega$ m" for n in UNIFORM]
    leg = ax.legend(handles, labels, loc="lower left", frameon=False, title=r"$k = 1/h$ (circles), $\pi/L$ (squares)",
                    title_fontsize=FS, ncols=2)
    leg._legend_box.align = "left"
    ax.set_ylim(1e-12, 0.2)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    ax.set_xlabel(r"Horizontal wavenumber $k\delta$")
    ax.set_ylabel(r"$|J|$ left at the first phase reversal")
    for ax, letter in zip(axes, "ab", strict=True):
        ax.set_xlim(kd[0], kd[-1])
        panel_label(ax, letter)
    return fig


def fig_maps(data: dict):
    """Semi-major |J| (log, relative to the surface peak) and Re J direction at four depths."""
    apply_style()
    fig, axes = plt.subplots(2, 4, figsize=figure_size("double", 70), layout="constrained", sharex=True,
                             sharey=True)
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=1.5 / 72, wspace=0.02, hspace=0.02)
    norm = LogNorm(1e-3, 1.0)
    levels = np.logspace(-3, 0, 13)
    for r, name in enumerate(("uniform 100", "PV98")):
        e_c, n_c, maps = data["maps"][name]
        E, N = np.meshgrid(e_c / 1e3, n_c / 1e3)
        peak = semi_major(maps[0.0]).max()
        sym = r"\delta" if name.startswith("uniform") else r"\delta^*"
        for col, f in enumerate(MAP_DEPTHS):
            ax = axes[r, col]
            J = maps[f]
            mag = semi_major(J) / peak
            cs = ax.contourf(E, N, np.clip(mag, 1.001e-3, 1.0), levels=levels, norm=norm, cmap=GROUND_CMAP)
            cs.set_rasterized(True)
            sl = (slice(5, None, 12), slice(3, None, 12))
            _direction_arrows(ax, E[sl], N[sl], J[1].real[sl], J[0].real[sl], spacing=12 * (e_c[1] - e_c[0]) / 1e3)
            _draw_u_current(ax, L / 1e3)
            ax.set_aspect("equal")
            ax.set_xlim(-EAST / 1e3, EAST / 1e3)
            ax.set_ylim(-NORTH / 1e3, NORTH / 1e3)
            ax.xaxis.set_major_locator(FixedLocator([-1000, 0, 1000]))
            ax.yaxis.set_major_locator(FixedLocator([-1000, 0, 1000]))
            ax.set_title(rf"$z$ = {f:g}$\,{sym}$" + (r" (surface)" if f == 0 else ""), fontsize=FONTS["label_pt"])
            if col == 0:
                ax.set_ylabel(f"{'Uniform 100 Ω m' if r == 0 else 'PV98'}\nNorth (km)")
            if r == 1:
                ax.set_xlabel("East (km)")
            panel_label(ax, "abcdefgh"[4 * r + col])
    cb = fig.colorbar(cs, ax=axes, shrink=0.85, pad=0.01, aspect=30)
    cb.set_label(r"$|J|$ / surface peak (largest over a cycle)")
    cb.set_ticks([1e-3, 1e-2, 1e-1, 1])
    return fig


def fig_sections(data: dict):
    """(a, b) Re J_east on the midplane; (c) |J| at the centre against depth;
    (d) current within |x| < X at fixed depths."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=figure_size("double", 118), layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.06, hspace=0.06)
    lin = 1e-3
    norm = SymLogNorm(linthresh=lin, linscale=0.3, vmin=-1, vmax=1, base=10)
    levels = np.concatenate([-np.logspace(0, -3, 13), np.logspace(-3, 0, 13)])
    for ax, name in zip(axes[0], ("uniform 100", "PV98"), strict=True):
        xs, zs, sec = data["sections"][name]
        d = scale(name, T_MAIN)
        F = sec.real / np.max(np.abs(sec[0].real))
        cs = ax.contourf(xs / 1e3, zs / d, F, levels=levels, norm=norm, cmap="RdBu_r", extend="both")
        cs.set_rasterized(True)
        ax.contour(xs / 1e3, zs / d, F, levels=[0.0], colors=PALETTE["ink"], linewidths=0.5)
        ax.invert_yaxis()
        sym = r"\delta" if name.startswith("uniform") else r"\delta^*"
        ax.set_ylabel(rf"Depth $z/{sym}$")
        ax.set_xlabel("North (km)")
        ax.set_title(("Uniform 100 Ω m" if name.startswith("uniform") else "PV98")
                     + r": Re $J_{\rm east}$ on the midplane", fontsize=FONTS["label_pt"], pad=7)
        ax.xaxis.set_major_locator(MultipleLocator(500))
        if name == "PV98":
            for zi in (20e3, 50e3):
                ax.axhline(zi / d, color=PALETTE["ink_secondary"], linewidth=0.5, linestyle=(0, (3, 2)))
        ax.plot([0], [0], marker="o", markersize=5.5, markerfacecolor=PALETTE["white"], markeredgecolor="#D0582F",
                markeredgewidth=0.9, clip_on=False, zorder=6)
        ax.plot([0], [0], marker="o", markersize=1.9, color="#D0582F", clip_on=False, zorder=7)
    cb = fig.colorbar(cs, ax=axes[0], shrink=0.9, pad=0.01, aspect=25)
    cb.set_label(r"Re $J_{\rm east}$ / surface peak")
    cb.set_ticks([-1, -1e-1, -1e-2, 0, 1e-2, 1e-1, 1])
    cb.set_ticklabels(["−1", "−0.1", "−0.01", "0", "0.01", "0.1", "1"])
    cb.ax.minorticks_off()
    # (c) |J| at the centre against depth
    ax = axes[1, 0]
    for name, color in zip(UNIFORM, RHO_COLORS, strict=True):
        z, J = data["profiles"][name, T_MAIN]
        d = scale(name, T_MAIN)
        a = semi_major(J[:, :, 0].T)
        ax.semilogy(z / d, a / a[0], color=color, label=rf"{name.split()[1]} $\Omega$ m ($\delta/h$ = {d / H:.2g})")
    zz = np.linspace(0, 4, 50)
    ax.semilogy(zz, np.exp(-zz), color=PALETTE["ink"], linestyle=(0, (1, 1.5)), linewidth=0.9,
                label=r"plane wave $e^{-z/\delta}$")
    ax.set_xlim(0, 4)
    ax.set_ylim(1e-4, 1.5)
    ax.set_xlabel(r"Depth $z/\delta$")
    ax.set_ylabel(r"$|J|$ / $|J|$ at the surface (centre)")
    ax.legend(loc="lower left", frameon=False, fontsize=FONTS["legend_pt"])
    # (d) running integral at fixed depths
    ax = axes[1, 1]
    styles = [dict(color=PALETTE["ink"]), dict(color=RHO_COLORS[2], linestyle=(0, (4, 2))),
              dict(color=RHO_COLORS[1], linestyle=(0, (1, 1.5))), dict(color=RHO_COLORS[0], linestyle="dashdot")]
    for f, st in zip(MAP_DEPTHS, styles, strict=True):
        c, Je, J0 = data["running"][f]
        Je = Je - J0  # without the periodic model's uniform k = 0 term: the infinite-domain answer
        X = np.arange(0.0, np.abs(c).max() + 1, c[1] - c[0])
        F = np.array([Je.real[np.abs(c) <= Xi + 1.0].sum() for Xi in X]) * (c[1] - c[0])
        ax.plot(X[1:] / 1e3, F[1:] / np.abs(F).max(), label=rf"$z$ = {f:g}$\,\delta$", **st)
        print(f"running integral z = {f:g} delta: end value {F[-1] / np.abs(F).max():+.4f} of its extreme")
    ax.axhline(0.0, color=PALETTE["reference"], linewidth=0.6)
    ax.set_xscale("log")
    ax.set_xlim(20, 1e4)
    ax.axvline(0.5 * L / 1e3, color=PALETTE["reference"], linewidth=0.6, linestyle=(0, (1, 1.5)))
    ax.text(0.5 * L / 1e3 * 1.08, -0.05, r"$L/2$", fontsize=FS, color=PALETTE["ink_secondary"], va="top")
    ax.set_xlabel(r"Half-width $X$ (km)")
    ax.set_ylabel(r"$\int_{-X}^{X}$ Re $J_{\rm east}\,dx$ (normalized)")
    ax.legend(loc="lower left", frameon=False, fontsize=FONTS["legend_pt"])
    for ax, letter in zip(axes.ravel(), "abcd", strict=True):
        panel_label(ax, letter)
    return fig


def save_checked(fig, name: str) -> list[Path]:
    problems = check_print_legibility(fig)
    if problems:
        raise SystemExit(f"{name}: " + "; ".join(problems))
    return save_figure(fig, OUT_DIR / name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docs", action="store_true", help=f"also copy the PNGs to {DOCS_FIGURES}")
    ap.add_argument("--reuse", action="store_true", help=f"plot from {CACHE.name} if it exists")
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.reuse and CACHE.exists():
        data = pickle.loads(CACHE.read_bytes())
        if not isinstance(data.get("running"), dict) or len(next(iter(data["running"].values()))) != 3:
            running(data)  # caches from before the k = 0 term was kept
            CACHE.write_bytes(pickle.dumps(data))
    else:
        data = compute()
        CACHE.write_bytes(pickle.dumps(data))
    rows = metrics(data)
    table = table_markdown(rows)
    (OUT_DIR / "depth_metrics.md").write_text(table + "\n")
    print(table)
    written = []
    written += save_checked(fig_theory(), "depth_theory")
    written += save_checked(fig_maps(data), "depth_maps")
    written += save_checked(fig_sections(data), "depth_sections")
    for p in written:
        print(p.relative_to(PROJECT_ROOT))
    if args.docs:
        for p in written:
            if p.suffix == ".png":
                shutil.copy2(p, DOCS_FIGURES / p.name)
                print("docs:", (DOCS_FIGURES / p.name).relative_to(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
