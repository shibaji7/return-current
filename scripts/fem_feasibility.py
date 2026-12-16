"""FEM feasibility study for *In Search of Return Currents*.

Runs the 1-D and 2-D finite-element checks of ``induction_fem``, prints the
validation tables, writes them to ``outputs/fem/fem_summary.md`` and draws
four figures (PNG 300 dpi + PDF) into ``outputs/fem/``:

* ``fem_1d_validation``      1-D FEM convergence and the C-response C(k)
* ``fem_2d_surface_fields``  2-D FEM vs exact vs CIM surface fields (PV98, Case A)
* ``fem_return_current``     where the return current flows under a line current
* ``fem_coast``              how an ocean-continent coast redistributes it

    python scripts/fem_feasibility.py            # production meshes (about 1-2 min)
    python scripts/fem_feasibility.py --quick    # coarser meshes (about 20 s)
    python scripts/fem_feasibility.py --docs     # also copy the PNGs to docs/figures/
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from induction_fem.fem1d import layered_mesh, observed_orders, refine, solve_te1d  # noqa: E402
from induction_fem.fem2d import CoastModel, LayeredModel, MeshSpec, solve_line_current  # noqa: E402
from induction_fem.reference import (  # noqa: E402
    MU0,
    LayeredEarth,
    LineSource,
    c_response,
    cim_return_fraction,
    cim_sheet_current,
    cim_surface_fields,
    image_depth,
    layer_currents,
    layered_profile,
    line_source_surface_fields,
    pv98_earth,
    return_fraction,
    sheet_current,
)
from return_current.cases import get_case  # noqa: E402
from return_current.currents import ampere_cumulative_current  # noqa: E402
from return_current.earth_model import two_layer_fields  # noqa: E402
from return_current.style import (  # noqa: E402
    FONTS,
    PALETTE,
    apply_style,
    case_style,
    check_print_legibility,
    figure_size,
    panel_label,
    reference_line_kwargs,
    save_figure,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "fem"
DOCS_FIGURES = PROJECT_ROOT / "docs" / "figures"
SRC = LineSource(h=110e3, I=1e6)
PERIODS = (300.0, 3600.0)
Y_PROFILE = 1000e3
EARTHS: dict[str, LayeredEarth] = {n: LayeredEarth.from_case(get_case(n)) for n in "ABC"}
EARTHS["PV98"] = pv98_earth()
RE_COLOR, IM_COLOR = PALETTE["deep_blue"], PALETTE["accent_red"]
CIM_DASH = (0, (4, 2))


def earth_style(name: str) -> dict:
    if name in "ABC":
        return case_style(name)
    return {"color": PALETTE["ink"], "linestyle": (0, (1, 1.2))}


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(b)))


def fmt_c(z: complex, nd: int = 1) -> str:
    sign = "+" if z.imag >= 0 else "−"
    return f"{z.real:.{nd}f} {sign} {abs(z.imag):.{nd}f}i"


class Report:
    """Collects Markdown tables, prints them and writes them to a file."""

    def __init__(self) -> None:
        self.lines: list[str] = ["# FEM feasibility: validation tables", "",
                                 "Written by `scripts/fem_feasibility.py`. Line current h = 110 km, I = 1 MA.", ""]

    def section(self, title: str) -> None:
        self.add(f"## {title}", "")

    def add(self, *lines: str) -> None:
        for line in lines:
            print(line)
            self.lines.append(line)

    def table(self, header: list[str], rows: list[list[str]]) -> None:
        self.add("| " + " | ".join(header) + " |", "|" + "---|" * len(header))
        for r in rows:
            self.add("| " + " | ".join(r) + " |")
        self.add("")

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n")
        return path


# =============================================================== 1-D studies
def _l2_error(sol, earth: LayeredEarth, T: float, k: float) -> float:
    gx, gw = np.polynomial.legendre.leggauss(6)
    v = sol.vertices
    h = np.diff(v)
    zq = (v[:-1, None] + 0.5 * h[:, None] * (gx[None, :] + 1.0)).ravel()
    wq = (0.5 * h[:, None] * gw[None, :]).ravel()
    Eex, _ = layered_profile(k, T, earth, zq)
    err = np.sqrt(np.sum(wq * np.abs(sol.E_at(zq) - Eex) ** 2))
    return float(err / np.sqrt(np.sum(wq * np.abs(Eex) ** 2)))


def study_1d(rep: Report) -> dict:
    rep.section("1-D FEM, plane wave (k = 0) vs return_current")
    rows = []
    for name in "ABC":
        case = get_case(name)
        earth = EARTHS[name]
        for T in PERIODS:
            f = two_layer_fields(case.rho1, case.rho2, case.d, T)
            p = image_depth(T, earth)
            for degree in (1, 2):
                s = solve_te1d(earth, T, degree=degree)
                v = s.vertices
                in1 = v <= case.d
                Eref = f.E(v, in1)
                ja = abs(s.J_at(case.d, "above")[0] / (f.E1(case.d) / case.rho1) - 1)
                jb = abs(s.J_at(case.d, "below")[0] / (f.E2(case.d) / case.rho2) - 1)
                rows.append([name, f"{T:g}", f"P{degree}", f"{v.size - 1}",
                             f"{abs(s.p - p) / abs(p):.1e}",
                             f"{np.max(np.abs(s.E_at(v) - Eref)) / np.max(np.abs(Eref)):.1e}",
                             f"{max(ja, jb):.1e}",
                             f"{np.max(np.abs(s.cumulative_current() - ampere_cumulative_current(f, v, in1))):.1e}",
                             f"{abs(s.total_current() - 1.0):.0e}",
                             f"{abs(s.centroid_depth() - p) / abs(p):.1e}"])
    rep.table(["Case", "T (s)", "elem.", "N", "p rel. err", "max E err / max E", "J(d∓) rel. err",
               "max ∣∫J − (H0 − H)∣ / H0", "∣I_tot − H0∣", "centroid − p"], rows)
    p_ref = image_depth(300.0, EARTHS["PV98"])
    p_fem = solve_te1d(EARTHS["PV98"], 300.0).p
    rep.add(f"PV98 at T = 300 s: p = {fmt_c(p_ref / 1e3, 2)} km (recursion), {fmt_c(p_fem / 1e3, 2)} km (P2 FEM); "
            f"PV98 quote 57 − 42i km.", "")

    rep.section("1-D FEM convergence (nested bisection, PV98 and Case A, T = 300 s)")
    conv = {}
    rows = []
    for name in ("PV98", "A"):
        earth = EARTHS[name]
        for k in (0.0, 1.0 / SRC.h):
            C = c_response(k, 300.0, earth)
            base = layered_mesh(earth, 300.0, k, elems_per_decay=2)
            for degree in (1, 2):
                hs, eC, eE, eL2 = [], [], [], []
                for r in range(6):
                    v = refine(base, r)
                    s = solve_te1d(earth, 300.0, k=k, degree=degree, vertices=v)
                    Eex, _ = layered_profile(k, 300.0, earth, v)
                    hs.append(np.max(np.diff(v)))
                    eC.append(abs(s.C - C) / abs(C))
                    eE.append(np.max(np.abs(s.E_at(v) - Eex)) / np.max(np.abs(Eex)))
                    eL2.append(_l2_error(s, earth, 300.0, k))
                conv[(name, k, degree)] = (np.array(hs), np.array(eC))
                usable = np.array(eC) > 1e-11  # stop before round-off
                oC = observed_orders(np.array(hs)[usable], np.array(eC)[usable])
                rows.append([name, "0" if k == 0 else "1/h", f"P{degree}", f"{eC[0]:.1e} → {eC[-1]:.1e}",
                             f"{np.median(oC):.2f}", f"{np.median(observed_orders(hs, eE)):.2f}",
                             f"{np.median(observed_orders(hs, eL2)):.2f}"])
    rep.table(["Earth", "k", "elem.", "C(k) rel. err (5 bisections)", "order C", "order nodal E", "order L2 E"], rows)

    rep.section("1-D FEM at k > 0 vs the layered recursion (P2, default mesh, T = 300 s)")
    rows = []
    for name, earth in EARTHS.items():
        errs = []
        for kh in (0.1, 1.0, 10.0):
            k = kh / SRC.h
            s = solve_te1d(earth, 300.0, k=k)
            errs.append(abs(s.C - c_response(k, 300.0, earth)) / abs(c_response(k, 300.0, earth)))
        rows.append([name] + [f"{e:.1e}" for e in errs])
    rep.table(["Earth", "kh = 0.1", "kh = 1", "kh = 10"], rows)

    k_line = np.geomspace(1e-8, 2e-4, 300)
    k_pts = np.geomspace(2e-8, 1e-4, 11)
    ck = {}
    for name in ("A", "PV98"):
        earth = EARTHS[name]
        p = image_depth(300.0, earth)
        ck[name] = {
            "k": k_line,
            "C": c_response(k_line, 300.0, earth),
            "C_cim": np.tanh(k_line * p) / k_line,
            "k_pts": k_pts,
            "C_fem": np.array([solve_te1d(earth, 300.0, k=k).C for k in k_pts]),
        }
    return {"conv": conv, "ck": ck}


# =============================================================== 2-D studies
def study_2d_validation(rep: Report, spec: MeshSpec) -> dict:
    rep.section("2-D FEM vs exact and CIM vs exact (surface fields, |y| ≤ 1000 km)")
    rep.add(f"Mesh: box half-width R = {spec.R / 1e3:g} km, profile spacing {spec.h_prof / 1e3:g} km, "
            f"refined {spec.refine}×. Errors are max |X − X_exact| / max |X_exact| over |y| ≤ 1000 km.", "")
    rows, keep = [], {}
    y_dense = np.linspace(-Y_PROFILE, Y_PROFILE, 801)
    for T in PERIODS:
        for name, earth in EARTHS.items():
            t0 = time.perf_counter()
            sol = solve_line_current(LayeredModel(earth), T, SRC, spec)
            dt = time.perf_counter() - t0
            m = np.abs(sol.y) <= Y_PROFILE
            ex = line_source_surface_fields(sol.y[m], T, earth, SRC)
            p = image_depth(T, earth)
            cim = cim_surface_fields(sol.y[m], T, p, SRC)
            fem = {"E": sol.surface_E()[m], "By": sol.surface_By()[m], "Bz": sol.surface_Bz()[m]}
            rows.append([name, f"{T:g}", fmt_c(p / 1e3),
                         *(f"{rel(fem[q], ex[q]):.1e}" for q in ("E", "By", "Bz")),
                         *(f"{rel(cim[q], ex[q]):.1e}" for q in ("E", "By", "Bz")),
                         f"{sol.n_unknowns / 1e3:.0f}k / {dt:.1f} s"])
            if T == 300.0:
                keep[name] = {
                    "sol": sol,
                    "y_fem": sol.y[m],
                    "fem": fem,
                    "y": y_dense,
                    "exact": line_source_surface_fields(y_dense, T, earth, SRC),
                    "cim": cim_surface_fields(y_dense, T, p, SRC),
                }
    rep.table(["Earth", "T (s)", "p (km)", "FEM E_x", "FEM B_y", "FEM B_z", "CIM E_x", "CIM B_y", "CIM B_z",
               "unknowns / solve"], rows)
    return keep


def study_return_current(rep: Report, spec: MeshSpec, validation: dict) -> dict:
    rep.section("Return current: total, depth centroid and lateral spread (1-D earths)")
    rows = []
    for T in PERIODS:
        for name, earth in EARTHS.items():
            sol = validation[name]["sol"] if T == 300.0 else solve_line_current(LayeredModel(earth), T, SRC, spec)
            p = image_depth(T, earth)
            tot = sol.total_earth_current() / (-SRC.I)
            Yg = np.geomspace(1e3, 1e8, 600)
            F = return_fraction(Yg, T, earth, SRC).real
            y50, y90 = np.interp(0.5, F, Yg) / 1e3, np.interp(0.9, F, Yg) / 1e3
            split = layer_currents(0.0, T, earth, -1j * (2 * np.pi / T) * MU0 * (-SRC.I))[:, 0] / (-SRC.I)
            top = sol.total_earth_current(sol.element_mask(lambda Y, Z: (Z > 0) & (Z < earth.interfaces[0])))
            rows.append([name, f"{T:g}", fmt_c(tot, 4), fmt_c(sol.depth_centroid() / 1e3, 2), fmt_c(p / 1e3, 2),
                         f"{y50:.0f}", f"{y90:.0f}", fmt_c(top / (-SRC.I), 3), fmt_c(split[0], 3)])
    rep.table(["Earth", "T (s)", "FEM I_earth / (−I)", "FEM centroid (km)", "p (km)", "Y₅₀ (km)", "Y₉₀ (km)",
               "FEM top-layer share", "plane-wave I₁/H₀"], rows)
    rep.add("Y₅₀, Y₉₀: half-widths |y| < Y holding 50 % and 90 % of the in-phase return current (exact). "
            "The top-layer share of the laterally integrated current equals the plane-wave layer split "
            "(k = 0 component).", "")

    # lateral distribution for PV98 at 300 s
    earth, T = EARTHS["PV98"], 300.0
    sol = validation["PV98"]["sol"]
    p = image_depth(T, earth)
    yc, K = sol.sheet_current()
    m = np.abs(yc) <= Y_PROFILE
    Kex = sheet_current(yc[m], T, earth, SRC)
    Y = np.array([55e3, 110e3, 250e3, 500e3, 1000e3, 5000e3])
    Fe, Ff, Fc = return_fraction(Y, T, earth, SRC), sol.return_fraction(Y), cim_return_fraction(Y, p, SRC)
    rep.add(f"PV98, T = 300 s: K(y) FEM vs exact {rel(K[m], Kex):.1e}, CIM sheet vs exact "
            f"{rel(cim_sheet_current(yc[m], p, SRC), Kex):.1e} (max over |y| ≤ 1000 km, relative to peak).", "")
    rep.table(["Y (km)"] + [f"{v / 1e3:g}" for v in Y],
              [["exact"] + [fmt_c(v, 3) for v in Fe], ["FEM"] + [fmt_c(v, 3) for v in Ff],
               ["CIM sheet"] + [fmt_c(v, 3) for v in Fc]])

    # outer-box convergence
    rep.section("Total earth current vs outer-box half-width R (T = 300 s)")
    Rs = np.array([5e5, 1e6, 2e6, 5e6, 1e7, 2e7, 5e7, 1e8, 1e9])
    box = {}
    rows = []
    coarse = MeshSpec(R=1.0, h_prof=20e3, n_skin=spec.n_skin, growth=spec.growth)
    for name, earth in EARTHS.items():
        pk = image_depth(300.0, earth)
        I = []
        for R in Rs:
            coarse.R = R
            I.append(solve_line_current(LayeredModel(earth), 300.0, SRC, coarse).total_earth_current() / (-SRC.I))
        I = np.array(I)
        box[name] = {"R": Rs, "deficit": 1.0 - I, "hp": SRC.h + pk}
        coeff = (1.0 - I[-2]) * Rs[-2] / (SRC.h + pk)
        rich = (Rs[-1] * I[-1] - Rs[-2] * I[-2]) / (Rs[-1] - Rs[-2])
        rows.append([name] + [f"{abs(1 - v):.1e}" for v in I[[0, 2, 4, 7, 8]]] + [fmt_c(coeff, 3), f"{abs(rich - 1):.0e}"])
    rep.table(["Earth", "R = 500 km", "2000 km", "10⁴ km", "10⁵ km", "10⁶ km", "(1 − I/(−I))·R/(h + p)",
               "Richardson error"], rows)
    rep.add("|1 − I_earth/(−I)|: the part of the return current carried by the box walls (E = 0 makes them "
            "perfect conductors). It falls as 1.18 (h + p)/R, the Lorentzian tail of the return current.", "")
    return {
        "sol": sol,
        "yc": yc[m],
        "K": K[m],
        "y": np.linspace(-Y_PROFILE, Y_PROFILE, 801),
        "K_exact": sheet_current(np.linspace(-Y_PROFILE, Y_PROFILE, 801), T, earth, SRC),
        "K_cim": cim_sheet_current(np.linspace(-Y_PROFILE, Y_PROFILE, 801), p, SRC),
        "Y": np.geomspace(5e3, 1e8, 300),
        "F_exact": return_fraction(np.geomspace(5e3, 1e8, 300), T, earth, SRC),
        "F_cim": cim_return_fraction(np.geomspace(5e3, 1e8, 300), p, SRC),
        "Y_fem": np.geomspace(5e3, 0.9 * spec.R, 40),
        "F_fem": sol.return_fraction(np.geomspace(5e3, 0.9 * spec.R, 40)),
        "p": p,
        "box": box,
    }


def study_coast(rep: Report, spec: MeshSpec) -> dict:
    rep.section("Ocean-continent coast (ocean 0.3 Ω m, 4 km, y < 0, over PV98)")
    earth = EARTHS["PV98"]
    model = CoastModel(earth)
    ocean_1d = earth.with_top_layer(0.3, 4e3, "ocean over PV98")
    finer = MeshSpec(R=spec.R, Y_prof=spec.Y_prof, h_prof=spec.h_prof, n_skin=spec.n_skin, h_src=spec.h_src,
                     growth=spec.growth, refine=spec.refine + 1)
    rows, check_rows, keep = [], [], {}
    for T in PERIODS:
        oc_split = layer_currents(0.0, T, ocean_1d, -1j * (2 * np.pi / T) * MU0 * (-SRC.I))[0, 0] / (-SRC.I)
        for ys in (-300e3, 0.0, 300e3):
            src = LineSource(h=SRC.h, I=SRC.I, y0=ys)
            sol = solve_line_current(model, T, src, spec)
            land = solve_line_current(LayeredModel(earth), T, src, mesh=(sol.y, sol.z))  # same mesh, no ocean
            in_ocean = sol.element_mask(model.ocean_mask)
            tot = sol.total_earth_current()
            ocean = sol.total_earth_current(in_ocean)
            land_same = land.total_earth_current(land.element_mask(model.ocean_mask))
            m = np.abs(sol.y) <= Y_PROFILE
            dE = rel(sol.surface_E()[m], land.surface_E()[m])
            dBz = rel(sol.surface_Bz()[m], land.surface_Bz()[m])
            rows.append([f"{T:g}", f"{ys / 1e3:+.0f}", fmt_c(tot / (-src.I), 4), fmt_c(ocean / tot, 3),
                         fmt_c(land_same / land.total_earth_current(), 3), fmt_c(oc_split, 3),
                         fmt_c(sol.depth_centroid() / 1e3, 1), f"{dE:.2f}", f"{dBz:.2f}"])
            if T == 300.0:
                fine = solve_line_current(model, T, src, finer)
                ocean_f = fine.total_earth_current(fine.element_mask(model.ocean_mask))
                mf = np.zeros(fine.y.size, dtype=bool)
                mf[::2] = m  # nested meshes: every other refined node is a coarse node
                check_rows.append([f"{ys / 1e3:+.0f}", f"{sol.n_unknowns / 1e3:.0f}k → {fine.n_unknowns / 1e3:.0f}k",
                                   f"{abs(ocean_f / fine.total_earth_current() - ocean / tot):.1e}",
                                   f"{abs(fine.total_earth_current() - tot) / abs(tot):.1e}",
                                   f"{rel(sol.surface_E()[m], fine.surface_E()[mf]):.1e}",
                                   f"{rel(sol.surface_Bz()[m], fine.surface_Bz()[mf]):.1e}"])
                keep[ys] = {"sol": sol, "land": land}
    rep.table(["T (s)", "y_s (km)", "I_earth / (−I)", "ocean share", "same region, no coast",
               "1-D all-ocean top 4 km", "centroid (km)", "ΔE_x vs no coast", "ΔB_z vs no coast"], rows)
    rep.add("Shares are fractions of the total earth current. ΔX: max |X_coast − X_1D| / max |X_1D| over "
            "|y| ≤ 1000 km.", "")
    rep.add("Mesh refinement check (every element bisected once):", "")
    rep.table(["y_s (km)", "unknowns", "Δ ocean share", "Δ total", "Δ surface E_x", "Δ surface B_z"], check_rows)
    return keep


# ==================================================================== figures
def _legend_methods(ax, fem_marker: bool = True, loc: str = "upper right") -> None:
    handles = [Line2D([], [], color=PALETTE["ink"], label="Exact"),
               Line2D([], [], color=PALETTE["ink"], linestyle=CIM_DASH, label="CIM")]
    if fem_marker:
        handles.insert(1, Line2D([], [], color=PALETTE["ink"], linestyle="none", marker="o", markersize=3.5,
                                 markerfacecolor="none", label="FEM"))
    handles += [Line2D([], [], color=RE_COLOR, label="Re"), Line2D([], [], color=IM_COLOR, label="Im")]
    ax.legend(handles=handles, loc=loc, ncol=1, handlelength=2.2)


def _block_map(ax, sol, ylim, zlim, value, **kw):
    """Smooth (Gouraud) map of ``value(J)`` drawn block by block, each block a
    region of constant conductivity, so J = sigma E jumps exactly at the layer
    and coast boundaries. Returns the last QuadMesh (for a colourbar)."""
    y_lo, y_hi = sol.y[sol.y <= ylim[0]].max(), sol.y[sol.y >= ylim[1]].min()  # cover the whole window
    z_lo, z_hi = sol.z[sol.z <= zlim[0]].max(), sol.z[sol.z >= zlim[1]].min()
    yb = [y_lo] + [v for v in sol.model.y_lines if y_lo < v < y_hi] + [y_hi]
    zb = [z_lo] + [v for v in sol.model.z_lines if z_lo < v < z_hi] + [z_hi]
    pc = None
    for y0, y1 in zip(yb[:-1], yb[1:]):
        iy = (sol.y >= y0) & (sol.y <= y1)
        for z0, z1 in zip(zb[:-1], zb[1:]):
            iz = (sol.z >= z0) & (sol.z <= z1)
            sig = float(np.asarray(sol.model.sigma(np.array([0.5 * (y0 + y1)]), np.array([0.5 * (z0 + z1)])))[0])
            V = value(sig * sol.E[np.ix_(iy, iz)])
            pc = ax.pcolormesh(sol.y[iy] / 1e3, sol.z[iz] / 1e3, V.T, shading="gouraud", rasterized=True,
                               antialiased=False, **kw)
    ax.set_xlim(ylim[0] / 1e3, ylim[1] / 1e3)
    ax.set_ylim(zlim[1] / 1e3, zlim[0] / 1e3)
    ax.grid(False)
    return pc


def fig_1d(data: dict):
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=figure_size("double", 74), layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.06)
    ax = axes[0]
    for (name, k, degree), (h, e) in data["conv"].items():
        if name != "PV98":
            continue
        ok = e > 1e-12
        ax.loglog(h[ok] / 1e3, e[ok], color=RE_COLOR if degree == 1 else IM_COLOR,
                  linestyle="solid" if k == 0 else CIM_DASH, marker="o" if k == 0 else "s", markersize=3,
                  markerfacecolor="none", label=f"P{degree}, k = {'0' if k == 0 else '1/h'}")
    h, e1 = data["conv"][("PV98", 0.0, 1)]
    _, e2 = data["conv"][("PV98", 0.0, 2)]
    h = h / 1e3
    for order, err, factor in [(2, e1, 6.0), (4, e2, 1 / 12)]:
        seg = slice(2, 5)  # h decreases along the arrays
        guide = factor * err[2] * (h[seg] / h[2]) ** order
        ax.loglog(h[seg], guide, **reference_line_kwargs())
        if order == 2:  # label at the small-h end, above the P1 data
            ax.text(h[4], guide[-1], "slope 2 ", fontsize=FONTS["annotation_pt"], color=PALETTE["ink_secondary"],
                    va="bottom", ha="right")
        else:  # label at the large-h end, below the P2 data
            ax.text(h[2], guide[0], " slope 4", fontsize=FONTS["annotation_pt"], color=PALETTE["ink_secondary"],
                    va="top", ha="left")
    ax.set_xlabel("Largest element (km)")
    ax.set_ylabel(r"$|C_h - C|\,/\,|C|$")
    ax.set_title("1-D FEM convergence, PV98")
    ax.legend(loc="lower right")
    limits = {"re": (0, 70), "im": (-10, 50)}
    for ax, part, lab, key in [(axes[1], np.real, r"Re $C(k)$ (km)", "re"),
                               (axes[2], lambda z: -np.imag(z), r"$-$Im $C(k)$ (km)", "im")]:
        for name, d in data["ck"].items():
            st = earth_style(name)
            ax.semilogx(d["k"] * 1e3, part(d["C"]) / 1e3, color=st["color"], label=f"{name}: recursion")
            ax.semilogx(d["k"] * 1e3, part(d["C_cim"]) / 1e3, color=st["color"], linestyle=CIM_DASH,
                        linewidth=0.9, label=rf"{name}: CIM kernel $\tanh(kp)/k$")
            ax.semilogx(d["k_pts"] * 1e3, part(d["C_fem"]) / 1e3, linestyle="none", marker="o", markersize=3.5,
                        markerfacecolor="none", color=st["color"], label=f"{name}: FEM")
        ax.axvline(1e3 / SRC.h, **reference_line_kwargs())
        ax.text(1e3 / SRC.h, 0.02, r" $k = 1/h$", transform=ax.get_xaxis_transform(), va="bottom",
                fontsize=FONTS["annotation_pt"], color=PALETTE["ink_secondary"])
        ax.set_ylim(*limits[key])
        ax.set_xlim(1e-5, 2e-1)
        ax.set_xlabel(r"Wavenumber $k$ (km$^{-1}$)")
        ax.set_ylabel(lab)
        ax.set_title(r"C-response, $T$ = 300 s")
    handles, labels = axes[1].get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center", ncol=3)
    for i, ax in enumerate(axes):
        panel_label(ax, "abc"[i])
    return fig


def fig_surface(keep: dict):
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=figure_size("double", 112), layout="constrained", sharex=True)
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.05, hspace=0.06)
    quantities = [("E", 1e3, r"$E_x$", r"$E_x$ (V km$^{-1}$)"), ("By", 1e9, r"$B_y$", r"$B_y$ (nT)"),
                  ("Bz", 1e9, r"$B_z$", r"$B_z$ (nT)")]
    for row, name in enumerate(("PV98", "A")):
        d = keep[name]
        stride = max(1, d["y_fem"].size // 45)
        for col, (q, scale, short, lab) in enumerate(quantities):
            ax = axes[row, col]
            for part, color in ((np.real, RE_COLOR), (np.imag, IM_COLOR)):
                ax.plot(d["y"] / 1e3, part(d["exact"][q]) * scale, color=color)
                ax.plot(d["y"] / 1e3, part(d["cim"][q]) * scale, color=color, linestyle=CIM_DASH, linewidth=0.9)
                ax.plot(d["y_fem"][::stride] / 1e3, part(d["fem"][q][::stride]) * scale, linestyle="none",
                        marker="o", markersize=3, markerfacecolor="none", markeredgewidth=0.7, color=color)
            ax.axhline(0.0, color=PALETTE["reference"], linewidth=0.5, zorder=0)
            ax.set_ylabel(lab)
            ax.set_xlim(-Y_PROFILE / 1e3, Y_PROFILE / 1e3)
            if row == 1:
                ax.set_xlabel(r"$y$ (km)")
            ax.set_title(f"{'PV98' if name == 'PV98' else 'Case A'}: {short}")
            panel_label(ax, "abcdef"[3 * row + col])
    _legend_methods(axes[0, 0], loc="lower right")
    return fig


def fig_return(data: dict):
    apply_style()
    fig = plt.figure(figsize=figure_size("double", 128), layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.06, hspace=0.06)
    gs = fig.add_gridspec(2, 2)
    panels = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    # (a) map of Re J
    ax = panels[0]
    sol = data["sol"]
    ylim, zlim = (-650e3, 650e3), (0.0, 200e3)
    iy, iz = (sol.y >= ylim[0]) & (sol.y <= ylim[1]), (sol.z >= zlim[0]) & (sol.z <= zlim[1])
    Jr = (sol.current_density()[np.ix_(iy[:-1] & iy[1:], iz[:-1] & iz[1:])]).real * 1e6
    lim = float(np.max(np.abs(Jr)))
    pc = _block_map(ax, sol, ylim, zlim, lambda J: J.real * 1e6, cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -lim, lim))
    ax.axhline(data["p"].real / 1e3, color=PALETTE["ink"], linewidth=0.8, linestyle=CIM_DASH)
    ax.text(-640, data["p"].real / 1e3 + 2, rf"Re $p$ = {data['p'].real / 1e3:.0f} km", ha="left", va="top",
            fontsize=FONTS["annotation_pt"])
    for zi in EARTHS["PV98"].interfaces:
        ax.axhline(zi / 1e3, color=PALETTE["ink_secondary"], linewidth=0.4)
    ax.plot([0.0], [0.0], marker="v", markersize=5, color=PALETTE["ink"], clip_on=False, zorder=5)
    ax.set_xlabel(r"$y$ (km)")
    ax.set_ylabel("Depth (km)")
    cb = fig.colorbar(pc, ax=ax, pad=0.01)
    cb.set_label(r"Re $J_x$ ($\mu$A m$^{-2}$)")
    ax.set_title(r"PV98, $T$ = 300 s; 1 MA at 110 km above $\blacktriangledown$", pad=8)
    # (b) K(y)
    ax = panels[1]
    for part, color in ((np.real, RE_COLOR), (np.imag, IM_COLOR)):
        ax.plot(data["y"] / 1e3, part(data["K_exact"]), color=color)
        ax.plot(data["y"] / 1e3, part(data["K_cim"]), color=color, linestyle=CIM_DASH, linewidth=0.9)
        st = max(1, data["yc"].size // 45)
        ax.plot(data["yc"][::st] / 1e3, part(data["K"][::st]), linestyle="none", marker="o", markersize=3,
                markerfacecolor="none", markeredgewidth=0.7, color=color)
    ax.axhline(0.0, color=PALETTE["reference"], linewidth=0.5, zorder=0)
    ax.set_xlim(-Y_PROFILE / 1e3, Y_PROFILE / 1e3)
    ax.set_xlabel(r"$y$ (km)")
    ax.set_ylabel(r"$K(y) = \int_0^\infty J_x\,dz$ (A m$^{-1}$)")
    ax.set_title("Depth-integrated earth current")
    _legend_methods(ax, loc="lower right")
    # (c) cumulative fraction
    ax = panels[2]
    for part, color in ((np.real, RE_COLOR), (np.imag, IM_COLOR)):
        ax.semilogx(data["Y"] / 1e3, part(data["F_exact"]), color=color)
        ax.semilogx(data["Y"] / 1e3, part(data["F_cim"]), color=color, linestyle=CIM_DASH, linewidth=0.9)
        ax.semilogx(data["Y_fem"] / 1e3, part(data["F_fem"]), linestyle="none", marker="o", markersize=3,
                    markerfacecolor="none", markeredgewidth=0.7, color=color)
    for frac in (0.5, 0.9):
        ax.axhline(frac, **reference_line_kwargs())
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(5, 1e5)
    ax.set_xlabel(r"Half-width $Y$ (km)")
    ax.set_ylabel(r"$\int_{-Y}^{Y} K\,dy\;/\;(-I)$")
    ax.set_title("Return current within $|y| < Y$")
    _legend_methods(ax, loc="lower right")
    ax.get_legend().set_bbox_to_anchor((1.0, 0.1), transform=ax.transAxes)
    # (d) box convergence
    ax = panels[3]
    for name, d in data["box"].items():
        st = earth_style(name)
        ax.loglog(d["R"] / 1e3, np.abs(d["deficit"]), color=st["color"], linestyle=st["linestyle"], marker="o",
                  markersize=2.5, label=name)
    ax.text(0.03, 0.04, r"All earths: $1 - I_{\rm earth}/(-I) \approx 1.18\,(h+p)/R$",
            transform=ax.transAxes, fontsize=FONTS["annotation_pt"], color=PALETTE["ink_secondary"])
    ax.set_xlabel(r"Outer box half-width $R$ (km)")
    ax.set_ylabel(r"$|1 - I_{\rm earth}/(-I)|$")
    ax.set_title(r"Total earth current $\to -I$ ($T$ = 300 s)")
    ax.legend(loc="upper right", ncol=2)
    for letter, a in zip("abcd", panels):
        panel_label(a, letter)
    return fig


def fig_coast(keep: dict):
    apply_style()
    fig = plt.figure(figsize=figure_size("double", 130), layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.06, hspace=0.06)
    gs = fig.add_gridspec(2, 2)
    colors = {-300e3: case_style("A")["color"], 0.0: case_style("B")["color"], 300e3: case_style("C")["color"]}
    # (a) log10 |J| map, y_s = 0
    ax = fig.add_subplot(gs[0, 0])
    sol = keep[0.0]["sol"]
    pc = _block_map(ax, sol, (-400e3, 400e3), (0.0, 80e3), lambda J: np.log10(np.abs(J) + 1e-30), cmap="viridis",
                    vmin=-8, vmax=-3)
    for zi in (4.0, 20.0, 50.0):
        ax.axhline(zi, color=PALETTE["white"], linewidth=0.4)
    ax.axvline(0.0, color=PALETTE["white"], linewidth=0.6)
    ax.plot([0.0], [0.0], marker="v", markersize=5, color=PALETTE["ink"], clip_on=False, zorder=5)
    ax.text(-390, 76, "ocean side", color=PALETTE["white"], fontsize=FONTS["annotation_pt"], va="bottom")
    ax.text(390, 76, "land side", color=PALETTE["white"], fontsize=FONTS["annotation_pt"], va="bottom", ha="right")
    ax.set_xlabel(r"$y$ (km)")
    ax.set_ylabel("Depth (km)")
    cb = fig.colorbar(pc, ax=ax, pad=0.01)
    cb.set_label(r"log$_{10}\,|J_x|$ (A m$^{-2}$)")
    ax.set_title(r"Source over the coast ($y_s$ = 0, $\blacktriangledown$), $T$ = 300 s", pad=8)
    # (b)-(d) profiles
    panels = [
        (gs[0, 1], lambda s: s.sheet_current(), np.real, r"Re $K(y)$ (A m$^{-1}$)", "Depth-integrated earth current"),
        (gs[1, 0], lambda s: (s.y, s.surface_E() * 1e3), np.abs, r"$|E_x|$ at surface (V km$^{-1}$)",
         "Surface electric field"),
        (gs[1, 1], lambda s: (s.y, s.surface_Bz() * 1e9), np.real, r"Re $B_z$ at surface (nT)",
         "Surface vertical field"),
    ]
    axes = [ax]
    bz_min = 0.0
    for spec, getter, part, ylab, title in panels:
        ax = fig.add_subplot(spec)
        axes.append(ax)
        for ys, d in keep.items():
            for key, ls, lw in (("sol", "solid", None), ("land", CIM_DASH, 0.9)):
                yv, val = getter(d[key])
                m = np.abs(yv) <= Y_PROFILE
                kw = {"linewidth": lw} if lw else {}
                ax.plot(yv[m] / 1e3, part(val[m]), color=colors[ys], linestyle=ls, **kw)
                if "B_z" in ylab:
                    bz_min = min(bz_min, float(np.min(part(val[m]))))
        ax.axvline(0.0, color=PALETTE["ink_secondary"], linewidth=0.5)
        ax.axhline(0.0, color=PALETTE["reference"], linewidth=0.5, zorder=0)
        ax.set_xlim(-Y_PROFILE / 1e3, Y_PROFILE / 1e3)
        ax.set_xlabel(r"$y$ (km); ocean at $y<0$")
        ax.set_ylabel(ylab)
        ax.set_title(title)
    axes[3].set_ylim(-1600, 900)
    axes[3].annotate(f"spikes at the coast\n(to {bz_min:.0f} nT)", xy=(0, -1600), xytext=(80, -1350),
                     fontsize=FONTS["annotation_pt"], color=PALETTE["ink_secondary"], va="center",
                     arrowprops={"arrowstyle": "->", "color": PALETTE["ink_secondary"], "linewidth": 0.6})
    handles = [Line2D([], [], color=colors[ys], label=rf"$y_s$ = {ys / 1e3:+.0f} km") for ys in keep]
    handles += [Line2D([], [], color=PALETTE["ink"], label="with coast"),
                Line2D([], [], color=PALETTE["ink"], linestyle=CIM_DASH, linewidth=0.9, label="no coast (1-D PV98)")]
    axes[1].legend(handles=handles, loc="lower left")
    for letter, a in zip("abcd", axes):
        panel_label(a, letter)
    return fig


def save_checked(fig, stem: str) -> Path:
    problems = check_print_legibility(fig)
    if problems:
        raise RuntimeError(f"{stem}: {problems}")
    return save_figure(fig, OUT_DIR / stem)[0]


# ======================================================================= main
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="coarser 2-D meshes (no refinement)")
    ap.add_argument("--docs", action="store_true", help=f"copy the PNGs to {DOCS_FIGURES} with an fem_ prefix")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    spec = MeshSpec(R=1e8, refine=0 if args.quick else 1)
    rep = Report()
    d1 = study_1d(rep)
    val = study_2d_validation(rep, spec)
    ret = study_return_current(rep, spec, val)
    coast = study_coast(rep, spec)
    summary = rep.write(OUT_DIR / "fem_summary.md")
    print(f"wrote {summary}")
    pngs = [
        save_checked(fig_1d(d1), "fem_1d_validation"),
        save_checked(fig_surface(val), "fem_2d_surface_fields"),
        save_checked(fig_return(ret), "fem_return_current"),
        save_checked(fig_coast(coast), "fem_coast"),
    ]
    for p in pngs:
        print(f"saved {p} (+ .pdf)")
    if args.docs:
        DOCS_FIGURES.mkdir(parents=True, exist_ok=True)
        for p in pngs:
            name = p.name if p.name.startswith("fem_") else f"fem_{p.name}"
            print(f"copied {shutil.copy2(p, DOCS_FIGURES / name)}")
    print(f"done in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
