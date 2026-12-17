"""Coupled 2.5-D FEM: the finite electrojet over a straight coast (docs Section 5.8).

* ``fem_coast25d_maps``     Re K, the depth-integrated earth current, under the
  1000 km electrojet: no coast, and the electrojet 300 km offshore, over the
  coast and 300 km inland.
* ``fem_coast25d_profiles`` the current crossing the electrojet's midplane,
  with the ocean's part, for the three coast positions; and the current that
  crosses the coastline, along it.

Source and earth as in Sections 3 and 5.7: I0 = 1 MA at 110 km, L = 1000 km,
PV98 earth, T = 300 s. The ocean is that of Section 5.4 (0.3 ohm m, 4 km deep).
The coast runs east-west, parallel to the electrojet, with the ocean to the
south (x < x_c). One coupled (E_y, H_y) solve per wavenumber
(``induction_fem.fem25d_coupled``); about 4 minutes in all.

Run:  python scripts/make_fem_coast_figures.py [--docs] [--reuse]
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
from matplotlib.ticker import MultipleLocator  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from electrojet_cim.fields import return_current_across_midplane, u_current_solution  # noqa: E402
from electrojet_cim.plotting import (  # noqa: E402
    DEFAULT_LAYERS,
    FIGURE_GRID,
    GROUND_CMAP,
    _direction_arrows,
    _draw_u_current,
    _map_axes,
)
from induction_fem.fem2d import CoastModel, LayeredModel, MeshSpec, solve_line_current  # noqa: E402
from induction_fem.fem25d import DEFAULT_PERIOD  # noqa: E402
from induction_fem.fem25d_coupled import u_current_coupled  # noqa: E402
from induction_fem.reference import LineSource, pv98_earth  # noqa: E402
from return_current.style import (  # noqa: E402
    FONTS,
    PALETTE,
    apply_style,
    case_style,
    check_print_legibility,
    figure_size,
    panel_label,
    save_figure,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "fem"
DOCS_FIGURES = PROJECT_ROOT / "docs" / "figures"
CACHE = OUT_DIR / "fem_coast25d_cache.pkl"
EARTH = pv98_earth()
T, I0, L, H = 300.0, 1e6, 1000e3, 110e3
# (key, coast position x_c, label, style): the ocean lies at x < x_c, so x_c > 0 puts the electrojet over the sea
COASTS = (
    ("offshore", 300e3, "Electrojet 300 km offshore", "A"),
    ("coast", 0.0, "Electrojet over the coast", "B"),
    ("inland", -300e3, "Electrojet 300 km inland", "C"),
)
MAP_EAST = np.arange(-1500e3, 1500e3 + 1.0, 20e3)
MAP_NORTH = np.arange(-1000e3, 1000e3 + 1.0, 20e3)
ARROW_STEP = 5  # arrows every 100 km
ALONG = np.arange(0.0, 10240e3 + 1.0, 5e3)  # half a period along the coast
K_LEVELS = np.arange(0.0, 2.51, 0.25)  # A/m, shared by all maps
OCEAN_COLOR = PALETTE["deep_blue"]
# Midplane budgets stop at |x| = 1000 km. The model is a row of electrojets a period P apart along
# y, whose net current through the midplane is -I0 L / P (-0.049 I0) rather than 0; nearly all of that
# sits in the far forward current, so within 1000 km the period changes the budgets by < 0.002 I0.
NEAR = 1000e3


def _north_grid(xc: float | None) -> np.ndarray:
    """The map rows, plus 2 km rows within 40 km of the coast (its edge strip is a few km wide)."""
    if xc is None:
        return MAP_NORTH
    return np.union1d(MAP_NORTH, xc + np.arange(-40e3, 40e3 + 1.0, 2e3))


def _split(K: np.ndarray, dx: np.ndarray, near: np.ndarray | None = None) -> tuple[float, float]:
    """Westward (return) and eastward parts of Re K integrated across the midplane, / I0
    (only over the columns where ``near`` is true, if given)."""
    w = dx if near is None else dx * near
    return float(np.sum(np.minimum(K.real, 0.0) * w) / I0), float(np.sum(np.maximum(K.real, 0.0) * w) / I0)


def summarize(sol, xc: float | None) -> dict:
    north = _north_grid(xc)
    out = {"north": north, "K": sol.sheet_current(north, MAP_EAST), "seconds": sol.info["seconds"],
           "n_unknowns": sol.n_unknowns, "n_k": sol.ks.size, "residual": sol.info["max_residual"]}
    dx = np.diff(sol.x)
    out["x_mid"], out["K_mid"] = sol.midplane_current()
    near = np.abs(out["x_mid"]) <= NEAR
    out["R_minus"], out["R_plus"] = _split(out["K_mid"], dx, near)
    for name in sol.K_hat:
        if name != "all":
            K = sol.midplane_current(name)[1]
            out[f"K_mid_{name}"] = K
            out[f"{name}_minus"], out[f"{name}_plus"] = _split(K, dx, near)
    if xc is not None:
        out["K_coast"] = sol.coast_current(ALONG)
        out["crossing"] = complex(np.trapezoid(out["K_coast"], ALONG) / I0)
    return out


def validate_layered(sol) -> dict:
    """The coupled form over the layered earth against the exact solution of Section 3."""
    exact = u_current_solution(I0 + 0j, L, H, T, DEFAULT_LAYERS, grid=FIGURE_GRID)
    X, Y, K = exact.integrated_current_on_grid()
    ix, iy = np.flatnonzero(np.abs(X[0]) <= 1000e3), np.flatnonzero(np.abs(Y[:, 0]) <= 1500e3)
    K_ex = K[:, iy][:, :, ix].transpose(0, 2, 1)  # (2, n_north, n_east)
    K_fem = sol.sheet_current(X[0, ix], Y[iy, 0])
    out = {f"{c} {p.__name__}": float(np.max(np.abs(p(K_fem[i]) - p(K_ex[i]))) / np.max(np.abs(p(K_ex[i]))))
           for i, c in enumerate(("K_north", "K_east")) for p in (np.real, np.imag)}
    # the reference's k = 0 cell is I0 L / 2; the FEM's row of electrojets has I0 L: a uniform -I0 L / (2 P^2)
    W = np.array([100e3, 300e3, 1000e3, 3000e3, 5000e3])
    ref = return_current_across_midplane(exact, W) / I0 - L / (2 * DEFAULT_PERIOD**2) * 2 * W
    out["midplane"] = float(np.max(np.abs(sol.current_within(W) - ref)))
    return out


def compute() -> dict:
    data: dict = {}
    # no coast; its currents in each coast case's ocean region give the "same region" reference
    regions = {key: CoastModel(EARTH, coast_y=xc).ocean_mask for key, xc, _, _ in COASTS}
    lay = u_current_coupled(LayeredModel(EARTH), T, I0, L, H, regions=regions)
    data["layered"] = summarize(lay, None)
    data["validation"] = validate_layered(lay)
    for key, xc, _, _ in COASTS:
        model = CoastModel(EARTH, coast_y=xc)
        data[key] = summarize(u_current_coupled(model, T, I0, L, H), xc)
        line = solve_line_current(model, T, LineSource(h=H, I=I0), MeshSpec(R=1e8, refine=1))  # infinite electrojet
        data[key]["line_share"] = line.total_earth_current(line.element_mask(model.ocean_mask)) / line.total_earth_current()
        print(f"{key}: {data[key]['n_k']} wavenumbers x {data[key]['n_unknowns']} unknowns in "
              f"{data[key]['seconds']:.0f} s (max residual {data[key]['residual']:.0e})", flush=True)
    data["te_coast"] = summarize(u_current_coupled(CoastModel(EARTH, coast_y=0.0), T, I0, L, H, te_only=True), 0.0)
    return data


# ----------------------------------------------------------------------- figures
def fig_maps(data: dict):
    """Re K under the finite electrojet: no coast and three coast positions."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=figure_size("double", 118), layout="constrained")
    fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=2.0 / 72, wspace=0.03, hspace=0.05)
    panels = [("layered", None, "No coast (PV98)")] + [(k, xc, lab) for k, xc, lab, _ in COASTS]
    fs = FONTS["annotation_pt"]
    cs = None
    for ax, (key, xc, title), letter in zip(axes.ravel(), panels, "abcd", strict=True):
        d = data[key]
        Kn, Ke = d["K"][0].real, d["K"][1].real
        Hk, Vk = np.meshgrid(MAP_EAST / 1e3, d["north"] / 1e3)
        cs = ax.contourf(Hk, Vk, np.hypot(Kn, Ke), levels=K_LEVELS, cmap=GROUND_CMAP, extend="max", zorder=0)
        rows = np.flatnonzero(np.isin(d["north"], MAP_NORTH))[ARROW_STEP // 2 :: ARROW_STEP]
        cols = np.arange(ARROW_STEP // 2, MAP_EAST.size, ARROW_STEP)
        sl = np.ix_(rows, cols)
        _direction_arrows(ax, Hk[sl], Vk[sl], Ke[sl], Kn[sl], ARROW_STEP * 20.0)
        _draw_u_current(ax, L / 1e3)
        _map_axes(ax, title, hstep=500.0, vstep=500.0)
        ax.set_xlim(-1500, 1500)
        ax.set_ylim(-1000, 1000)
        if xc is not None:
            ax.axhline(xc / 1e3, color=PALETTE["white"], linewidth=1.0, zorder=2)
            ax.text(1470, xc / 1e3 - 25, "ocean", color=PALETTE["white"], fontsize=fs, ha="right", va="top", zorder=5)
            ax.text(1470, xc / 1e3 + 25, "land", color=PALETTE["white"], fontsize=fs, ha="right", va="bottom", zorder=5)
        panel_label(ax, letter)
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    for ax in axes[0]:
        ax.set_xlabel("")
    cb = fig.colorbar(cs, ax=axes, shrink=0.75, pad=0.01, aspect=30)
    cb.set_label(r"|Re $K$| (A m$^{-1}$)")
    cb.outline.set_linewidth(0.5)
    return fig


def fig_profiles(data: dict):
    """(a-c) Re K_east across the midplane, with the ocean's part; (d) current crossing the coast."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=figure_size("double", 112), layout="constrained")
    fig.get_layout_engine().set(w_pad=2.0 / 72, h_pad=2.0 / 72, wspace=0.06, hspace=0.06)
    fs = FONTS["annotation_pt"]
    ref = dict(color=PALETTE["reference"], linewidth=0.6)
    lay = data["layered"]
    ylim = (-2.6, 0.8)
    for ax, (key, xc, title, _), letter in zip(axes.ravel()[:3], COASTS, "abc", strict=True):
        d = data[key]
        x = d["x_mid"] / 1e3
        ax.fill_between(x, 0.0, d["K_mid_ocean"].real, color=OCEAN_COLOR, alpha=0.25, linewidth=0, label="ocean's part")
        ax.plot(lay["x_mid"] / 1e3, lay["K_mid"].real, color=PALETTE["ink_secondary"], linestyle=(0, (4, 1.5)),
                linewidth=0.9, label="no coast")
        ax.plot(x, d["K_mid"].real, color=PALETTE["ink"], linewidth=1.1, label="with coast")
        ax.axhline(0.0, **ref)
        ax.axvline(xc / 1e3, color=PALETTE["ink_secondary"], linewidth=0.6, linestyle=(0, (1, 1.5)))
        ax.text(xc / 1e3 - 20, ylim[1] - 0.08, "ocean", ha="right", va="top", fontsize=fs, color=PALETTE["ink"])
        ax.text(xc / 1e3 + 20, ylim[1] - 0.08, "land", ha="left", va="top", fontsize=fs, color=PALETTE["ink"])
        win = np.abs(x) <= 1000
        lo, hi = d["K_mid"].real[win].min(), d["K_mid"].real[win].max()
        if lo < ylim[0]:
            ax.annotate(f"to {lo:.1f}", xy=(x[win][np.argmin(d['K_mid'].real[win])], ylim[0]),
                        xytext=(xc / 1e3 + 120, ylim[0] + 0.35), fontsize=fs, ha="left",
                        arrowprops=dict(arrowstyle="->", linewidth=0.6, color=PALETTE["ink"]))
        if hi > ylim[1]:
            ax.annotate(f"to {hi:.1f}", xy=(x[win][np.argmax(d['K_mid'].real[win])], ylim[1] - 0.25),
                        xytext=(xc / 1e3 + 150, ylim[1] - 0.55), fontsize=fs, ha="left", va="center",
                        arrowprops=dict(arrowstyle="->", linewidth=0.6, color=PALETTE["ink"]))
        ax.set_xlim(-1000, 1000)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(MultipleLocator(500.0))
        ax.set_title(title)
        ax.set_xlabel("North (km)")
        ax.set_ylabel(r"Re $K_{\rm east}$ at $y$ = 0 (A m$^{-1}$)")
        panel_label(ax, letter)
    axes[0, 0].legend(loc="lower left", frameon=False)
    axes[0, 1].set_ylabel("")
    ax = axes[1, 1]
    for key, _, title, case in COASTS:  # K_north is odd in y: the west half mirrors this one
        st = case_style(case)
        ax.plot(ALONG / 1e3, data[key]["K_coast"].real, color=st["color"], linestyle=st["linestyle"],
                linewidth=1.1, label=title.replace("Electrojet ", ""))
    ax.axhline(0.0, **ref)
    ax.axvline(L / 2e3, **ref)
    ax.set_xlim(0, 2500)
    ax.set_ylim(-0.32, 0.32)
    ax.xaxis.set_major_locator(MultipleLocator(500.0))
    ax.set_xlabel("East, along the coast (km)")
    ax.set_ylabel(r"Re $K_{\rm north}$ at the coast (A m$^{-1}$)")
    ax.set_title("Current crossing the coast (+: onto land)")
    ax.legend(loc="upper right", frameon=False)
    ax.text(L / 2e3 + 30, -0.30, "electrojet end", fontsize=fs, ha="left", va="bottom", color=PALETTE["ink_secondary"])
    panel_label(ax, "d")
    return fig


def save_checked(fig, stem: str) -> Path:
    problems = check_print_legibility(fig)
    if problems:
        raise RuntimeError(f"{stem}: {problems}")
    return save_figure(fig, OUT_DIR / stem)[0]


def report(data: dict) -> None:
    """The numbers quoted in docs Section 5.8 (real parts; budgets within |x| <= 1000 km)."""
    v = data["validation"]
    print("layered limit vs exact: max |FEM - exact| / peak: "
          + ", ".join(f"{k} {100 * e:.2f} %" for k, e in v.items() if k != "midplane")
          + f"; midplane current within |x| < X <= 5000 km: {v['midplane']:.1e} I0")
    lay = data["layered"]
    print(f"no coast: return (westward) {lay['R_minus']:.3f}, forward {lay['R_plus']:.3f} I0 within 1000 km; "
          f"peak |Re K| {np.max(np.hypot(*lay['K'].real)):.2f} A/m")
    print("| position | return R- (I0) | ocean share of R- | same region, no coast | infinite electrojet (2-D) "
          "ocean share | ocean share of forward R+ | crossing the coast, y > 0 (I0) | peak |Re K| (A/m) |")
    for key, _, title, _ in COASTS:
        d = data[key]
        print(f"| {title} | {d['R_minus']:.3f} | {d['ocean_minus'] / d['R_minus']:.3f} | "
              f"{lay[key + '_minus'] / lay['R_minus']:.3f} | {d['line_share'].real:.3f} | "
              f"{d['ocean_plus'] / d['R_plus']:.3f} (of {d['R_plus']:.3f}) | "
              f"{d['crossing'].real:+.3f}{d['crossing'].imag:+.3f}i | {np.max(np.hypot(*d['K'].real)):.2f} |")
    te, c = data["te_coast"], data["coast"]
    dK = np.max(np.hypot(*(te["K"].real - c["K"].real))) / np.max(np.hypot(*c["K"].real))
    print(f"TE-only (no coupling), electrojet over the coast: ocean share of R- {te['ocean_minus'] / te['R_minus']:.3f} "
          f"(coupled {c['ocean_minus'] / c['R_minus']:.3f}); max |dK| {100 * dK:.0f} % of the coupled peak")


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
    pngs = [save_checked(fig_maps(data), "fem_coast25d_maps"), save_checked(fig_profiles(data), "fem_coast25d_profiles")]
    for png in pngs:
        print(f"wrote {png.relative_to(PROJECT_ROOT)}")
        if args.docs:
            shutil.copy2(png, DOCS_FIGURES / png.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
