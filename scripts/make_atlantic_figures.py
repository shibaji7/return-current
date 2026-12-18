"""The return current over the real US Atlantic margin: thin-sheet model (docs/07 §7.6).

The same electrojet as everywhere (I0 = 1 MA, L = 1000 km, h = 110 km, 300 s,
PV98 earth), aligned east-west over the margin between Cape Hatteras and the
Gulf of Maine. The sea is a thin sheet of conductance depth/0.3 ohm m from NOAA's
ETOPO1 relief (electrojet_cim.bathymetry); the solver is
electrojet_cim.thin_sheet, checked against the coupled 2.5-D FEM over the docs/07
shelf (``--check``, which needs the FEM run cached by make_concept_figures.py).

Writes concept_3d_atlantic (Figure 7.7: compact, words only for the planes'
depths) and concept_3d_atlantic_labelled (every label and number) to
outputs/illustrations/; ``--docs`` copies the first to docs/figures/. The first
run downloads the relief (about 11 MB) into data/etopo/ (git-ignored) and
solves on a 2048^2 grid (several minutes); ``--reuse`` reads the cached result.
"""
from __future__ import annotations

import argparse
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from make_concept_figures import (  # noqa: E402
    DI_COAST,
    DOCS_FIGURES,
    EAST,
    NORTH_3D,
    OUT_DIR,
    compute_coast,
    fig_3d,
    save_checked,
    westward_under_electrojet,
)

from electrojet_cim.bathymetry import (  # noqa: E402
    aeqd_forward,
    fetch_etopo,
    read_etopo,
    sea_conductance_map,
)
from electrojet_cim.depth import effective_skin_depth  # noqa: E402
from electrojet_cim.plotting import DEFAULT_LAYERS  # noqa: E402
from electrojet_cim.spectral import SpectralGrid, u_current_spectrum  # noqa: E402
from electrojet_cim.thin_sheet import RHO_SEA, solve_thin_sheet  # noqa: E402

I0, L, H, T = 1e6, 1e6, 110e3, 300.0
LAT0, LON0 = 40.0, -72.5  # the electrojet's centre: over the shelf south of Long Island
BOX_LAT, BOX_LON = (25.0, 55.0), (-95.0, -45.0)
ETOPO = PROJECT_ROOT / "data" / "etopo" / "etopo1_atlantic.nc"
GRID = SpectralGrid(n=2048, dx=5e3)  # period 10 240 km
CHECK_GRID = SpectralGrid(n=1024, dx=5e3)
CACHE = OUT_DIR / "atlantic_cache.pkl"
PLANES = (1.0, 2.0)  # in delta* of the PV98 land column
TOL = 1e-7
DEEP_STEP = 2.5e3  # current between lines on the deeper planes (A): a tenth of the surface's
# lower and taller than the straight-coast view, so that no plane hides the one below it:
# planes 114 km apart clear the 2400 km deep map (with room for the perspective) when 114 km x 11 x cos 20 deg
# > 2400 km x sin 20 deg
ATLANTIC_VIEW = {"elev": 20, "azim": -64, "exaggeration": 11.0, "zoom": 1.0, "height_mm": 172, "fac_top_km": 60.0,
                 "rect": [0.075, 0.035, 0.925, 1.0]}
# compact and zoomed on the margin: no words but the planes' depths (the caption explains the rest)
COMPACT_EAST, COMPACT_NORTH = 1100e3, 900e3
COMPACT_VIEW = {"elev": 20, "azim": -64, "exaggeration": 9.0, "zoom": 1.0, "height_mm": 124, "fac_top_km": 60.0,
                "width": 88.0, "compact": True, "rect": [-0.247, -0.102, 1.472, 1.266]}  # axes past the edges: no margins
COMPACT_PLACES = ()  # no place names: the coastline speaks for itself
# (name, lat, lon, side of a point's label; None for a region)
PLACES = (("Cape Hatteras", 35.25, -75.53, "right"), ("New York", 40.71, -74.01, "left"),
          ("Gulf of Maine", 42.9, -68.3, None), ("Nova Scotia", 45.6, -61.2, None),
          ("Atlantic Ocean", 36.0, -64.0, None))


def window(c: np.ndarray, a: np.ndarray, east: float, north: float):
    """Crop a solver array ([east, north], sorted grid) to the map window; returns [north, east]."""
    ke, kn = np.abs(c) <= east, np.abs(c) <= north
    return c[ke], c[kn], a[ke][:, kn].T


def _places() -> list:
    out = []
    for name, la, lo_, side in PLACES:
        pn, pe = aeqd_forward(la, lo_, LAT0, LON0)
        out.append((name, float(pe), float(pn), side))
    return out


def compute(reuse: bool = False) -> dict:
    if reuse and CACHE.exists():
        data = pickle.loads(CACHE.read_bytes())
        data["map"]["places"] = _places()  # labels are not part of the solution
        data["deep_step"] = DEEP_STEP
        return data
    lat, lon, relief = read_etopo(fetch_etopo(ETOPO, BOX_LAT, BOX_LON))
    c = GRID.sorted_coords()
    north, east = np.meshgrid(c, c)  # [east, north], as the solver's arrays
    S = sea_conductance_map(lat, lon, relief, north, east, LAT0, LON0, RHO_SEA)
    t0 = time.time()
    sol = solve_thin_sheet(GRID, *u_current_spectrum(GRID, I0, L), H, T, DEFAULT_LAYERS, S, tol=TOL)
    seconds = time.time() - t0
    dstar = effective_skin_depth(DEFAULT_LAYERS, T)
    out = {"dstar": dstar, "below": {}, "names": {}, "west": {}, "step": DI_COAST, "deep_step": DEEP_STEP,
           "seconds": seconds,
           "iterations": sol.iterations, "residual": sol.residual, "grid": (GRID.n, GRID.dx)}
    e_w, n_w, out["below"][0.0] = window(c, sol.psi.real, EAST, NORTH_3D)
    out["east"], out["north"] = e_w, n_w
    out["names"][0.0] = r"$z$ = 0: all the earth current"
    for m in PLANES:
        d = m * dstar
        out["below"][d] = window(c, sol.stream_function_below(d).real, EAST, NORTH_3D)[2]
        out["names"][d] = rf"below $z$ = {m:g}$\,\delta^*$ ({d / 1e3:.0f} km)"
    for d, psi in out["below"].items():
        out["west"][d] = westward_under_electrojet(e_w, n_w, psi)
    # the sea's share of the current under the electrojet's middle, between the extremes of psi
    line = out["below"][0.0][:, int(np.argmin(np.abs(e_w)))]
    lo, hi = sorted((n_w[np.argmin(line)], n_w[np.argmax(line)]))
    i0 = int(np.argmin(np.abs(c)))
    strip = (c > lo) & (c < hi)
    out["sea_share"] = float(np.sum(sol.K_sheet.real[1, i0][strip]) / np.sum(sol.K_total.real[1, i0][strip]))
    out["strip"] = (lo, hi)
    # the map, finer than the solver grid, for drawing
    e_m = np.arange(-EAST, EAST + 1.0, 4e3)
    n_m = np.arange(-NORTH_3D, NORTH_3D + 1.0, 4e3)
    NM, EM = np.meshgrid(n_m, e_m, indexing="ij")
    depth = sea_conductance_map(lat, lon, relief, NM, EM, LAT0, LON0, RHO_SEA) * RHO_SEA
    out["map"] = {"east": e_m, "north": n_m, "depth": depth, "places": _places()}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(out))
    return out


def check() -> None:
    """Thin sheet against the coupled 2.5-D FEM over the docs/07 shelf (coastline
    under the electrojet), on the FEM's plotting grid; the gauges differ by a
    constant and the FEM's periodic I0 L x/P^2, fitted and removed."""
    from scipy.interpolate import RegularGridInterpolator  # noqa: PLC0415

    from induction_fem import ShelfModel, pv98_earth, shelf_steps  # noqa: PLC0415

    fem = compute_coast(reuse=True)
    model = ShelfModel(pv98_earth(), shelf_steps(), coast_y=0.0)
    g = CHECK_GRID
    c = g.sorted_coords()
    S = np.broadcast_to(model.water_depth(c) / RHO_SEA, (g.n, g.n)).copy()
    t0 = time.time()
    sol = solve_thin_sheet(g, *u_current_spectrum(g, I0, L), H, T, DEFAULT_LAYERS, S, tol=TOL)
    print(f"thin sheet over the docs/07 shelf: {g.n}^2 x {g.dx / 1e3:g} km, {sol.iterations} iterations, "
          f"{time.time() - t0:.0f} s")
    east, north = fem["east"], fem["north"]
    EE, NN = np.meshgrid(east, north)
    A = np.stack([np.ones(NN.size), NN.ravel()], axis=1)
    print("| plane | FEM peak (kA) | thin-sheet peak (kA) | largest difference (% of FEM peak) | "
          "beyond 300 km of the coast |")
    for d, psi_fem in fem["below"].items():
        psi = sol.psi.real if d == 0 else sol.stream_function_below(d).real
        ts = RegularGridInterpolator((c, c), psi)(np.stack([EE, NN], axis=-1))
        diff = ts - psi_fem
        coef, *_ = np.linalg.lstsq(A, diff.ravel(), rcond=None)
        resid = diff - (A @ coef).reshape(diff.shape)
        peak = np.abs(psi_fem).max()
        far = np.abs(NN) > 300e3
        print(f"| {d / 1e3:.0f} km | {peak / 1e3:.1f} | {np.abs(ts).max() / 1e3:.1f} | "
              f"{np.abs(resid).max() / peak:.1%} | {np.abs(resid[far]).max() / peak:.1%} |")
    i0 = int(np.argmin(np.abs(c)))
    line = sol.psi.real[i0]
    lo, hi = sorted((c[line.argmin()], c[line.argmax()]))
    strip = (c > lo) & (c < hi)
    share = np.sum(sol.K_sheet.real[1, i0][strip]) / np.sum(sol.K_total.real[1, i0][strip])
    west = westward_under_electrojet(c, c, sol.psi.real.T)
    print(f"sea share under the electrojet: thin sheet {share:.1%}, FEM {fem['sea_share']:.1%}")
    print(f"west under the electrojet (span of psi): thin sheet {west / 1e3:.1f} kA, FEM direct "
          f"{fem['west'][0.0] / 1e3:.1f} kA (includes its periodic I0 L x/P^2 over the strip)")


def compact(data: dict) -> dict:
    """The figure data cropped to the margin, with short plane names and the places in COMPACT_PLACES."""
    ke, kn = np.abs(data["east"]) <= COMPACT_EAST, np.abs(data["north"]) <= COMPACT_NORTH
    out = {**data, "east": data["east"][ke], "north": data["north"][kn],
           "below": {z: psi[kn][:, ke] for z, psi in data["below"].items()}}
    out["short_names"] = {z: r"$z$ = 0" if z == 0 else rf"below {z / data['dstar']:g}$\,\delta^*$"
                          for z in data["below"]}
    m = data["map"]
    me, mn = np.abs(m["east"]) <= COMPACT_EAST, np.abs(m["north"]) <= COMPACT_NORTH
    out["map"] = {"east": m["east"][me], "north": m["north"][mn], "depth": m["depth"][mn][:, me],
                  "places": [pl for pl in m["places"] if pl[0] in COMPACT_PLACES]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reuse", action="store_true", help="read the thin-sheet result from its cache")
    ap.add_argument("--check", action="store_true", help="compare with the 2.5-D FEM over the docs/07 shelf")
    ap.add_argument("--docs", action="store_true", help="copy the compact figure to docs/figures (Figure 7.7)")
    args = ap.parse_args(argv)
    if args.check:
        check()
        return 0
    data = compute(args.reuse)
    print(f"Atlantic: {data['grid'][0]}^2 x {data['grid'][1] / 1e3:g} km, {data['iterations']} iterations, "
          f"{data['seconds']:.0f} s, residual {data['residual']:.1e}")
    lo, hi = data["strip"]
    print(f"  the sea carries {data['sea_share']:.1%} of the current under the electrojet's middle "
          f"(north {lo / 1e3:.0f} to {hi / 1e3:.0f} km)")
    for d, west in data["west"].items():
        print(f"  below {d / 1e3:.0f} km: {west / 1e3:+.1f} kA west under the electrojet's middle (span of psi); "
              f"largest |psi| {np.abs(data['below'][d]).max() / 1e3:.1f} kA")
    written = save_checked(fig_3d(compact(data), COMPACT_VIEW), "concept_3d_atlantic")
    written += save_checked(fig_3d(data, ATLANTIC_VIEW), "concept_3d_atlantic_labelled")
    for p in written:
        print(p.relative_to(PROJECT_ROOT))
    if args.docs:
        src = OUT_DIR / "concept_3d_atlantic.png"
        shutil.copy2(src, DOCS_FIGURES / src.name)
        print("docs:", (DOCS_FIGURES / src.name).relative_to(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
