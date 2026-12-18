"""FEM counterparts of the Section 3.5 figures (where the return current flows).

* ``fem_ej_ground_current_pattern`` Fig. 3.2 from the 2.5-D FEM: Re J and Im J
  at 10 km depth under the finite (L = 1000 km) U-current, built from one 2-D
  FEM solve per wavenumber along the electrojet (``induction_fem.fem25d``).
* ``fem_ej_map_vs_exact`` that map next to the exact one (Fig. 3.2), with
  the difference.
* ``fem_ej_cross_section`` 2-D FEM, *infinite* electrojet: Re J and Im J in
  the vertical plane across it.
* ``fem_ej_return_current`` Fig. 3.3 for the infinite electrojet (2-D FEM),
  with the finite electrojet of Fig. 3.3 (exact solution) overlaid.

Source and earth as in Section 3: 1 MA at 110 km, PV98 earth, T = 300 s.

Run:  python scripts/make_fem_electrojet_figures.py [--docs]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.ticker import MaxNLocator, MultipleLocator  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from electrojet_cim.fields import return_current_across_midplane, u_current_solution  # noqa: E402
from electrojet_cim.plotting import (  # noqa: E402
    DEFAULT_LAYERS,
    DEFAULT_PARAMS,
    FIGURE_GRID,
    PERIOD_STYLES,
    _colorbar,
    _draw_u_current,
    _ground_map,
    _map_axes,
    SOURCE_COLOR,
    current_symbol,
)
from induction_fem.fem2d import LayeredModel, MeshSpec, solve_line_current  # noqa: E402
from induction_fem.fem25d import u_current_map  # noqa: E402
from induction_fem.reference import LineSource, image_depth, pv98_earth, return_fraction, sheet_current  # noqa: E402
from return_current.style import (  # noqa: E402
    FONTS,
    PALETTE,
    apply_style,
    check_print_legibility,
    figure_size,
    panel_label,
    save_figure,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "fem"
DOCS_FIGURES = PROJECT_ROOT / "docs" / "figures"
EARTH = pv98_earth()
SRC = LineSource(h=110e3, I=1e6)
SPEC = MeshSpec(R=1e8, refine=1)  # the production mesh of docs/05
SPEC_MAP = MeshSpec(R=1e8, refine=2)  # one more bisection for the smooth cross-section only
PERIODS = (60.0, 300.0, 3600.0)
T_MAIN = 300.0
HALF_WIDTHS = np.arange(0.0, 3000e3 + 1.0, 20e3)
ACROSS = np.linspace(-1000e3, 1000e3, 201)
ACROSS_LABEL = "Across the electrojet (km)"
FINITE_COLOR = PALETTE["accent_red"]
MAP_DEPTH = 10e3
MAP_NORTH = np.arange(-1000e3, 1000e3, 60e3)  # the Fig. 3.2 grid (every 3rd spectral node)
MAP_EAST = np.arange(-1500e3, 1500e3 + 1.0, 60e3)

# The finite electrojet of Section 3 is the same source and earth, but L = 1000 km.
assert DEFAULT_LAYERS[0] == (100.0, 20e3) and DEFAULT_PARAMS["h"] == SRC.h and DEFAULT_PARAMS["I0"] == SRC.I


def compute() -> dict:
    """FEM (infinite electrojet) and exact spectral (finite, L = 1000 km) results."""
    p = DEFAULT_PARAMS
    data: dict = {"fem": {}, "finite": {}}
    for T in PERIODS:
        sol = solve_line_current(LayeredModel(EARTH), T, SRC, SPEC)
        data["fem"][T] = {
            "sol": sol,
            "inside": -sol.return_fraction(HALF_WIDTHS),  # earth current within |x| < X, / I
            "exact_inside": -return_fraction(HALF_WIDTHS[1:], T, EARTH, SRC),
        }
        fin = u_current_solution(p["I0"], p["L"], p["h"], T, DEFAULT_LAYERS, grid=FIGURE_GRID)
        data["finite"][T] = {"inside": return_current_across_midplane(fin, HALF_WIDTHS) / p["I0"]}
        if T == T_MAIN:
            data["finite"][T]["K"] = fin.at_points(ACROSS, 0.0, which="K")[1]
    data["map"] = solve_line_current(LayeredModel(EARTH), T_MAIN, SRC, SPEC_MAP)
    sol = data["fem"][T_MAIN]["sol"]
    yc, K = sol.sheet_current()
    keep = np.abs(yc) <= 1.05e6
    data["fem_K"] = (yc[keep], K[keep])
    data["exact_K"] = sheet_current(yc[keep], T_MAIN, EARTH, SRC)
    data["p"] = image_depth(T_MAIN, EARTH)
    # 2.5-D FEM map of the finite electrojet, and the exact map at the same points
    data["map25"] = u_current_map(EARTH, T_MAIN, p["I0"], p["L"], p["h"], MAP_DEPTH, MAP_NORTH, MAP_EAST,
                                  spec=MeshSpec(R=1e8))
    exact = u_current_solution(p["I0"], p["L"], p["h"], T_MAIN, DEFAULT_LAYERS, depth=MAP_DEPTH, grid=FIGURE_GRID)
    N, E = np.meshgrid(MAP_NORTH, MAP_EAST, indexing="ij")
    data["map_exact_E"] = exact.at_points(N.ravel(), E.ravel(), which="E").reshape(2, *N.shape)
    return data


def fig_ground_pattern(data: dict):
    """Fig. 3.2 from the 2.5-D FEM: Re J and Im J at 10 km under the finite electrojet."""
    apply_style()
    m = data["map25"]
    H, V = np.meshgrid(m.east, m.north)  # [i_north, i_east]: east horizontal, north vertical
    fig, axes = plt.subplots(2, 1, figsize=figure_size("double", 150), layout="constrained")
    fig.get_layout_engine().set(w_pad=2.0 / 72, h_pad=3.0 / 72, hspace=0.06)
    for ax, (part, take), letter in zip(axes, (("Re", np.real), ("Im", np.imag)), "ab", strict=True):
        _ground_map(ax, H, V, take(m.J[1]), take(m.J[0]), "J_ground", f"|{part} J|",
                    f"{part} J at z = {m.depth / 1000:.0f} km (2.5-D FEM)", step=2)
        _draw_u_current(ax, DEFAULT_PARAMS["L"] / 1000.0)
        panel_label(ax, letter)
    return fig


def _layer_blocks(ax, sol, ylim, zlim, value, **kw):
    """Gouraud map of ``value(J)``, drawn layer by layer so that J = sigma E
    jumps exactly at the interfaces."""
    zb = [zlim[0]] + [z for z in sol.model.z_lines if zlim[0] < z < zlim[1]] + [zlim[1]]
    iy = (sol.y >= ylim[0] - 50e3) & (sol.y <= ylim[1] + 50e3)
    pc = None
    for z0, z1 in zip(zb[:-1], zb[1:]):
        iz = (sol.z >= z0) & (sol.z <= z1 + 20e3 * (z1 == zb[-1]))
        sig = float(EARTH.sigma_at(0.5 * (z0 + z1)))
        V = value(sig * sol.E[np.ix_(iy, iz)])
        pc = ax.pcolormesh(sol.y[iy] / 1e3, sol.z[iz] / 1e3, V.T, shading="gouraud", rasterized=True,
                           antialiased=False, **kw)
    ax.set_xlim(ylim[0] / 1e3, ylim[1] / 1e3)
    ax.set_ylim(zlim[1] / 1e3, zlim[0] / 1e3)
    ax.grid(False)
    return pc


def fig_map_vs_exact(data: dict):
    """Exact map (Fig. 3.2) | 2.5-D FEM map | |FEM - exact| as % of peak, for Re J and Im J."""
    apply_style()
    m = data["map25"]
    J_fem, J_ex = m.J, m.sigma * data["map_exact_E"]
    H, V = np.meshgrid(m.east, m.north)
    fig, axes = plt.subplots(2, 3, figsize=figure_size("double", 80), layout="constrained")
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=2.0 / 72, wspace=0.02, hspace=0.04)
    for r, (part, take) in enumerate((("Re", np.real), ("Im", np.imag))):
        for c, (J, name) in enumerate(((J_ex, "exact (Fig. 3.2)"), (J_fem, "2.5-D FEM"))):
            ax = axes[r, c]
            _ground_map(ax, H, V, take(J[1]), take(J[0]), "J_ground", f"|{part} J|", f"{part} J, {name}",
                        step=4, tick_km=1000.0)
            _draw_u_current(ax, DEFAULT_PARAMS["L"] / 1000.0)
        ax = axes[r, 2]
        d = 100.0 * np.hypot(*(take(J_fem) - take(J_ex))) / np.hypot(*take(J_ex)).max()
        cs = ax.contourf(H / 1e3, V / 1e3, d, levels=MaxNLocator(8).tick_values(0.0, d.max()), cmap="Greys", zorder=0)
        _map_axes(ax, f"{part}: |FEM - exact|", hstep=1000.0, vstep=1000.0)
        ax.plot([-500.0, 500.0], [0.0, 0.0], color=FINITE_COLOR, linewidth=1.2)
        _colorbar(ax, cs, "% of peak")
    for ax, letter in zip(axes.ravel(), "abcdef", strict=True):
        panel_label(ax, letter)
    for ax in axes[:, 1:].ravel():
        ax.set_ylabel("")
    return fig


def fig_cross_section(data: dict):
    """Counterpart of Fig. 3.2: Re J and Im J across the infinite electrojet."""
    apply_style()
    sol, p = data["map"], data["p"]
    fig, axes = plt.subplots(1, 2, figsize=figure_size("double", 66), layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.04)
    ylim, zlim = (-1000e3, 1000e3), (0.0, 200e3)
    win_y = (sol.yc >= ylim[0]) & (sol.yc <= ylim[1])
    win_z = (sol.zc >= zlim[0]) & (sol.zc <= zlim[1])
    J = sol.current_density()[np.ix_(win_y, win_z)] * 1e6  # uA/m^2
    for ax, part, name, letter in ((axes[0], np.real, "Re", "a"), (axes[1], np.imag, "Im", "b")):
        lim = float(np.max(np.abs(part(J))))
        pc = _layer_blocks(ax, sol, ylim, zlim, lambda E, part=part: part(E) * 1e6, cmap="RdBu_r",
                           norm=TwoSlopeNorm(0.0, -lim, lim))
        for zi in EARTH.interfaces:
            ax.axhline(zi / 1e3, color=PALETTE["ink_secondary"], linewidth=0.5)
        ax.axhline(10.0, color=PALETTE["ink"], linewidth=0.7, linestyle=(0, (1, 1.5)))
        ax.axhline(p.real / 1e3, color=PALETTE["ink"], linewidth=0.8, linestyle=(0, (4, 2)))
        current_symbol(ax, 0.0, 0.0, out_of_page=True, color=SOURCE_COLOR, clip_on=False)  # electrojet, toward the reader
        ax.xaxis.set_major_locator(MultipleLocator(500.0))
        ax.set_xlabel(ACROSS_LABEL)
        ax.set_title(rf"{name} $J$ along the electrojet, $T$ = {T_MAIN:.0f} s", pad=8)
        cb = fig.colorbar(pc, ax=ax, pad=0.01, fraction=0.06)
        cb.set_label(rf"{name} $J$ ($\mu$A m$^{{-2}}$)")
        panel_label(ax, letter)
    axes[0].set_ylabel("Depth (km)")
    fs = FONTS["annotation_pt"]
    ax = axes[0]
    for z, text in ((9.0, r"100 $\Omega$ m"), (35.0, r"2000 $\Omega$ m"), (180.0, r"50 $\Omega$ m")):
        ax.text(-980, z, text, ha="left", va="bottom" if z < 10 else "center", fontsize=fs, color=PALETTE["ink"])
    ax.text(980, p.real / 1e3 + 3, rf"Re $p$ = {p.real / 1e3:.0f} km", ha="right", va="top", fontsize=fs)
    ax.text(980, 9, "10 km (Fig. 3.2 depth)", ha="right", va="bottom", fontsize=fs)
    return fig


def fig_return_current(data: dict):
    """Counterpart of Fig. 3.3, with the finite electrojet overlaid."""
    apply_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figure_size("double", 76), layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.08)
    ref = dict(color=PALETTE["reference"], linewidth=0.6)

    yc, K = data["fem_K"]
    K_fin = data["finite"][T_MAIN]["K"]
    ax_a.plot(yc / 1e3, K.real, color=PALETTE["ink"], label="Re, infinite (FEM)")
    ax_a.plot(yc / 1e3, K.imag, color=PALETTE["ink_secondary"], linestyle=(0, (4, 1.5)),
              label="Im, infinite (FEM)")
    ax_a.plot(ACROSS / 1e3, K_fin.real, color=FINITE_COLOR, linewidth=1.0, label=r"Re, $L$ = 1000 km")
    ax_a.plot(ACROSS / 1e3, K_fin.imag, color=FINITE_COLOR, linewidth=1.0, linestyle=(0, (4, 1.5)),
              label=r"Im, $L$ = 1000 km")
    ax_a.axhline(0.0, **ref)
    ax_a.set_xlim(-1000, 1000)
    ax_a.xaxis.set_major_locator(MultipleLocator(500.0))
    ax_a.set_xlabel(ACROSS_LABEL)
    ax_a.set_ylabel(r"Depth-integrated current $K$ (A m$^{-1}$)")
    ax_a.set_title(rf"Across the electrojet, $T$ = {T_MAIN:.0f} s")
    ax_a.legend(loc="lower left", frameon=False)

    X = HALF_WIDTHS / 1e3
    for T, style in zip(PERIODS, PERIOD_STYLES, strict=True):
        ax_b.plot(X, data["fem"][T]["inside"].real, label=f"T = {T:.0f} s", **style)
        ax_b.plot(X, data["finite"][T]["inside"].real, color=FINITE_COLOR, linewidth=0.9,
                  linestyle=style["linestyle"])
    ax_b.axhline(0.0, **ref)
    ax_b.axhline(-1.0, **ref)
    ax_b.set_xlim(0.0, X[-1])
    ax_b.set_ylim(-1.05, 0.05)
    ax_b.xaxis.set_major_locator(MultipleLocator(1000.0))
    ax_b.set_xlabel("Half-width X (km)")
    ax_b.set_ylabel(r"Earth current within |x| < X, Re / $I$")
    ax_b.set_title("Return current under the electrojet")
    ax_b.legend(loc="center right", frameon=False)
    fs = FONTS["annotation_pt"]
    ax_b.text(2000, -0.80, "infinite electrojet (2-D FEM)", ha="center", va="center", fontsize=fs,
              color=PALETTE["ink"])
    ax_b.text(2000, -0.065, "finite, L = 1000 km (as Fig. 3.3b)", ha="center", va="center", fontsize=fs,
              color=PALETTE["ink"])
    panel_label(ax_a, "a")
    panel_label(ax_b, "b")
    return fig


def save_checked(fig, stem: str) -> Path:
    problems = check_print_legibility(fig)
    if problems:
        raise RuntimeError(f"{stem}: {problems}")
    return save_figure(fig, OUT_DIR / stem)[0]


def report(data: dict) -> None:
    """Print the FEM-vs-exact checks and the numbers quoted in the docs."""
    m, Ex = data["map25"], data["map_exact_E"]
    for name, part in (("Re", np.real), ("Im", np.imag)):
        err = np.max(np.abs(part(m.E) - part(Ex))) / np.max(np.abs(part(Ex)))
        print(f"2.5-D map, {name} J at {m.depth / 1e3:.0f} km: max |FEM - exact| {100 * err:.2f} % of peak "
              f"(peak {np.max(np.abs(part(m.J))) * 1e6:.2f} uA/m2)")
    print(f"2.5-D map: {m.n_wavenumbers} wavenumbers x {m.n_unknowns} unknowns in {m.info['seconds']:.1f} s")
    yc, K = data["fem_K"]
    err = np.max(np.abs(K - data["exact_K"])) / np.max(np.abs(data["exact_K"]))
    print(f"K(y), FEM vs exact infinite line, T = {T_MAIN:.0f} s: max error {100 * err:.2f} % of peak")
    print(f"peak Re K: infinite {K.real.min():.3f} A/m, finite L = 1000 km {data['finite'][T_MAIN]['K'].real.min():.3f} A/m")
    print("T (s) | FEM vs exact inside(X) | infinite at X = 250/500/1000/3000 km | finite min (at X)")
    for T in PERIODS:
        f, fin = data["fem"][T], data["finite"][T]
        e = np.max(np.abs(f["inside"][1:] - f["exact_inside"]))
        at = [f["inside"][np.argmin(np.abs(HALF_WIDTHS - x * 1e3))].real for x in (250, 500, 1000, 3000)]
        i = int(np.argmin(fin["inside"].real))
        print(f"{T:6.0f} | {e:.1e} | " + " / ".join(f"{a:.3f}" for a in at)
              + f" | {fin['inside'][i].real:.2f} at {HALF_WIDTHS[i] / 1e3:.0f} km")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--docs", action="store_true", help=f"also copy the PNGs to {DOCS_FIGURES}")
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = compute()
    report(data)
    pngs = [save_checked(fig_ground_pattern(data), "fem_ej_ground_current_pattern"),
            save_checked(fig_map_vs_exact(data), "fem_ej_map_vs_exact"),
            save_checked(fig_cross_section(data), "fem_ej_cross_section"),
            save_checked(fig_return_current(data), "fem_ej_return_current")]
    for png in pngs:
        print(f"wrote {png.relative_to(PROJECT_ROOT)}")
        if args.docs:
            shutil.copy2(png, DOCS_FIGURES / png.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
