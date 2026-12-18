"""Local (1-D) approximations against the coupled 2.5-D FEM at a coast and a shelf (docs Section 7.5).

David's test: the CIM (a plane-wave image used for a finite source, PV98) as it is
used in practice at a coast, i.e. with the image depth p of the column under each
point. Two local approximations of the field at the top of the solid earth:

* local 1-D exact: the exact layered solution of that column (no CIM error);
* local-p CIM: the CIM with the column's p, carried to the sea floor by the plane wave.

"local exact vs FEM" is the coast effect; "local CIM vs local exact" is the CIM's own
error. Profiles across the coast on the midplane (E_east) and at the electrojet's end
(E_north, y = 500 km). Needs the caches of make_fem_seafloor_figures.py (step coast)
and make_fem_shelf_figures.py (shelf).

* Fig. ``local_cim_profiles``  FEM, local exact and local CIM across the step coast
  and the 100 km shelf (coastline under the electrojet).
* Table (printed, and outputs/fem/local_cim_table.md): largest errors and the coast-
  effect width w10 against the adjustment distance sqrt(S R).

Run:  python scripts/make_local_cim_figures.py [--docs]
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_fem_coast_figures import COASTS, DOCS_FIGURES, EARTH, OCEAN_COLOR, OUT_DIR, PROJECT_ROOT, H, I0, L, T  # noqa: E402
from make_fem_seafloor_figures import CACHE as SEAFLOOR_CACHE  # noqa: E402
from make_fem_seafloor_figures import MV_KM, save_checked  # noqa: E402
from make_fem_shelf_figures import CACHE as SHELF_CACHE  # noqa: E402
from make_fem_shelf_figures import D_OCEAN, D_SHELF, END, POSITIONS, WIDTH, model_for  # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator  # noqa: E402

from electrojet_cim.local import (  # noqa: E402
    adjustment_distance,
    coast_effect_width,
    column_conductance,
    column_layers,
    local_seafloor_field,
    water_depth,
)
from induction_fem.fem2d import CoastModel  # noqa: E402
from return_current.style import FONTS, PALETTE, apply_style, figure_size, panel_label  # noqa: E402

PROFILE = 600e3  # |x - x_c| shown and scored
EDGE_GAP = 2e3  # the column at the foot of a step is singular: skip within 2 km of any step
FLOOR = 0.05  # relative errors use max(|E_FEM(x)|, FLOOR * peak)
CIM_COLOR = "#D0582F"


def resistance_below(layers) -> float:
    """Resistance (ohm m^2) of the finite layers below the top one: the resistive
    layers the surface current must cross to reach the conductive half-space."""
    return float(sum(rho * t for rho, t in layers[1:] if np.isfinite(t)))


def cases(step: dict, shelf: dict) -> list[dict]:
    out = []
    for key, xc, label, _ in COASTS:
        out.append(dict(name=f"step coast, {label[0].lower() + label[1:]}", kind="step", key=key, xc=xc,
                        model=CoastModel(EARTH, ocean_depth=D_OCEAN, coast_y=xc), fem=step[key]))
    for key, xc, width, label in POSITIONS:
        out.append(dict(name=f"100 km shelf, {label[0].lower() + label[1:]}", kind="shelf", key=key, xc=xc,
                        model=model_for(xc, width), fem=shelf[key]))
    return out


def evaluate(case: dict) -> dict:
    fem = case["fem"]
    x = fem["x_prof"]
    keep = np.abs(x - case["xc"]) <= PROFILE
    x = x[keep]
    east = np.array([0.0, END])
    E_fem = fem["E_prof"][:, keep]  # (2, n_x, [mid, end])
    loc = {m: local_seafloor_field(case["model"], T, I0, L, H, x, east, m) for m in ("exact", "cim")}
    edges = np.array(case["model"].y_lines if hasattr(case["model"], "water_depth") else [case["xc"]])
    clear = np.min(np.abs(x[:, None] - edges[None]), axis=1) > EDGE_GAP
    res = {"x": x, "fem": E_fem, "local": loc, "clear": clear}
    for j, c, tag in ((0, 1, "mid"), (1, 0, "end")):  # midplane E_east; end E_north
        f = E_fem[c, :, j]
        peak = np.abs(f[clear]).max()
        for m in ("exact", "cim"):
            e = loc[m][c, :, j]
            res[f"{tag}_{m}_max"] = float(np.abs(e - f)[clear].max() / peak)
            rel = np.abs(e - f) / np.maximum(np.abs(f), FLOOR * peak)
            rel[~clear] = 0.0
            res[f"{tag}_{m}_rel"] = rel
        ce = loc["cim"][c, :, j] - loc["exact"][c, :, j]
        res[f"{tag}_kernel_max"] = float(np.abs(ce)[clear].max() / peak)
        for side in ("sea", "land"):
            res[f"{tag}_w10_{side}"] = coast_effect_width(x, res[f"{tag}_exact_rel"], case["xc"], side)
    return res


def table(rows: list[tuple[dict, dict]]) -> str:
    lines = ["| Case | local exact vs FEM, midplane / end (% of peak) | local CIM vs FEM | CIM kernel (local CIM vs "
             "local exact) | w10 sea / land, midplane (km) | w10 sea / land, end (km) |",
             "|---|---|---|---|---|---|"]

    def km(v):
        return "–" if np.isnan(v) else f"{v / 1e3:.0f}"

    for case, r in rows:
        lines.append(f"| {case['name']} | {100 * r['mid_exact_max']:.0f} / {100 * r['end_exact_max']:.0f} | "
                     f"{100 * r['mid_cim_max']:.0f} / {100 * r['end_cim_max']:.0f} | "
                     f"{100 * r['mid_kernel_max']:.1f} / {100 * r['end_kernel_max']:.1f} | "
                     f"{km(r['mid_w10_sea'])} / {km(r['mid_w10_land'])} | {km(r['end_w10_sea'])} / {km(r['end_w10_land'])} |")
    return "\n".join(lines)


def adjustment_table(model) -> str:
    lines = ["| Column | S (S) | R (ohm m^2) | sqrt(S R) (km) |", "|---|---|---|---|"]
    for name, d in (("land (PV98)", 0.0), ("shelf, 200 m of sea water", D_SHELF), ("deep ocean, 4 km", D_OCEAN)):
        layers = column_layers(model, d)
        S, R = column_conductance(model, d), resistance_below(layers)
        lines.append(f"| {name} | {S:.0f} | {R:.3g} | {adjustment_distance(S, R) / 1e3:.0f} |")
    return "\n".join(lines)


def fig_profiles(step_case: dict, step_res: dict, shelf_case: dict, shelf_res: dict):
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=figure_size("double", 112), layout="constrained", sharex=True)
    fig.get_layout_engine().set(w_pad=2.0 / 72, h_pad=2.0 / 72, wspace=0.05, hspace=0.06)
    fs = FONTS["annotation_pt"]
    for col, (case, r, title) in enumerate(((step_case, step_res, "Step coast"),
                                             (shelf_case, shelf_res, f"{WIDTH / 1e3:.0f} km shelf"))):
        x = (r["x"] - case["xc"]) / 1e3
        depth = water_depth(case["model"], r["x"])
        for row, (j, c, ylabel) in enumerate(((0, 1, r"$|E_{\rm east}|$, midplane (mV km$^{-1}$)"),
                                              (1, 0, r"$|E_{\rm north}|$, $y$ = 500 km (mV km$^{-1}$)"))):
            ax = axes[row, col]
            lo, hi = 3.0, 3e3
            for sel, alpha in ((depth == D_SHELF, 0.10), (depth > D_SHELF, 0.22)):
                ax.fill_between(x, lo, hi, where=sel, color=OCEAN_COLOR, alpha=alpha, linewidth=0, step="mid")
            f = np.where(r["clear"], np.abs(r["fem"][c, :, j]), np.nan)
            ax.plot(x, MV_KM * f, color=PALETTE["ink"], linewidth=1.3, label="2.5-D FEM")
            ax.plot(x, MV_KM * np.abs(r["local"]["exact"][c, :, j]), color=OCEAN_COLOR, linewidth=1.0,
                    linestyle=(0, (4, 2)), label="local 1-D, exact")
            ax.plot(x, MV_KM * np.abs(r["local"]["cim"][c, :, j]), color=CIM_COLOR, linewidth=1.0,
                    linestyle=(0, (1, 1.2)), label="local 1-D, CIM")
            ax.set_yscale("log")
            ax.set_ylim(lo, hi)
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
            ax.set_xlim(-PROFILE / 1e3, PROFILE / 1e3)
            ax.xaxis.set_major_locator(FixedLocator([-600, -300, 0, 300, 600]))
            ax.axvline(0.0, color=PALETTE["ink_secondary"], linewidth=0.5)
            ax.text(-15, 0.95 * hi, "sea", ha="right", va="top", fontsize=fs, color=PALETTE["ink_secondary"])
            ax.text(15, 0.95 * hi, "land", ha="left", va="top", fontsize=fs, color=PALETTE["ink_secondary"])
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel("North of the coastline (km); electrojet over the coastline")
            panel_label(ax, "abcd"[2 * row + col])
        axes[0, col].set_title(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False, handlelength=2.6,
               columnspacing=2.0)
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--docs", action="store_true", help=f"also copy the PNG to {DOCS_FIGURES}")
    args = ap.parse_args(argv)
    for cache in (SEAFLOOR_CACHE, SHELF_CACHE):
        if not cache.exists():
            raise SystemExit(f"missing {cache.relative_to(PROJECT_ROOT)}: run its script first")
    step, shelf = pickle.loads(SEAFLOOR_CACHE.read_bytes()), pickle.loads(SHELF_CACHE.read_bytes())
    rows = [(c, evaluate(c)) for c in cases(step, shelf)]
    text = table(rows) + "\n\n" + adjustment_table(model_for(0.0, WIDTH)) + "\n"
    (OUT_DIR / "local_cim_table.md").write_text(text)
    print(text)
    by = {(c["kind"], c["key"]): (c, r) for c, r in rows}
    png = save_checked(fig_profiles(*by["step", "coast"], *by["shelf", "coast"]), "local_cim_profiles")
    print(f"wrote {png.relative_to(PROJECT_ROOT)}")
    if args.docs:
        shutil.copy2(png, DOCS_FIGURES / png.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
