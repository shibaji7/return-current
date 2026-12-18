# 7. A continental shelf, and the CIM at a coast

[← 6. Depth structure](06_depth_structure.md) · [Contents](README.md)

§5.8–5.9 put the finite electrojet over a straight coast: a 4 km ocean
ending in a vertical wall. Real coasts have a continental shelf of shallow
water and a slope down to the deep ocean. This section adds a generic shelf
to the coupled 2.5-D FEM (§7.1–7.4). It then tests the usual practical
shortcut, treating every place as its own 1-D earth with the CIM of §3,
against the FEM at the coast and the shelf (§7.5). Last, it puts the
electrojet over a real coast, the US Atlantic margin, with a thin-sheet model
of the sea on measured bathymetry (§7.6). Source, earth and period as in
§5.8: the PV98 U-current over the PV98 earth, $I_0$ = 1 MA, $L$ = 1000 km,
$h$ = 110 km, $T$ = 300 s; sea water 0.3 Ω m.

## 7.1 The model

**Geometry.** The sea lies north of the land, as in §5.8, so the ocean is at
$x < x_c$ for a coastline at $x_c$. From the coastline out:

- a flat **shelf**, 200 m of sea water, 100 km wide;
- a **slope** down to 4 km over 50 km (4.3° on average). It is built as four
  equal steps of 12.5 km, at the mid-depths 675, 1625, 2575 and 3525 m;
- the 4 km **deep ocean**.

The water replaces the top of the first PV98 layer (100 Ω m), so the deeper
structure is the same everywhere. The stepped slope keeps every interface on
a mesh line, so the element integrals stay exact. The 200 m of shelf water is
0.04 skin depths ($\delta$ = 4.8 km in sea water at 300 s). The mesh is
capped so that it holds at least two element rows (`ShelfModel.z_caps`).

**Runs** (`scripts/make_fem_shelf_figures.py`):

- *Position:* the coastline 300 km north of the electrojet (the electrojet over
  the deep ocean, 150 km beyond the foot of the slope), under it, and 300 km
  south of it (the electrojet inland). These match §5.8.
- *Shelf width:* 0 (slope only), 50, 100 and 200 km, with the coastline under
  the electrojet and the same 50 km slope. The step coast of §5.8 is the
  reference.

Each run has 64 000–95 000 unknowns and 209 wavenumbers along the
electrojet, and takes about 2 min (n_skin = 8, as in §5.9).

Code: `ShelfModel` and `shelf_steps` in `src/induction_fem/fem2d.py`; depth
slices (`depths=`, `depth_slice`) in `src/induction_fem/fem25d_coupled.py`.

## 7.2 Validation

| Check | Result |
|---|---|
| A single 4 km step is the coast of §5.8 | same mesh and conductivity, bit for bit; the step-coast run reproduces the §5.9 profiles exactly |
| A uniform 200 m sea on PV98 (coastline outside the box) vs the exact solution at the sea floor | ≤ 0.37 % of the peak, with two rows of water |
| Sections: $\int\sigma\mathbf E\,dz$ vs the current maps | equal to $10^{-12}$ |
| Depth slices vs the sections, and vs the exact solution (layered PV98) | equal to $10^{-12}$; ≤ 1.7 % of the peak at 80 km on the coarse test mesh (three elements per skin depth), ≤ 0.6 % above |
| No net current along the electrojet across a vertical plane (T2, §6.1), for each $k_y > 0$ | $5\times10^{-12}$ of the gross current; the $k_y = 0$ term is $-0.998\,I_0L$ (the infinite line's return, within the box error of §5.3) |
| Elements per skin depth doubled (n_skin 16; 100 km shelf, coastline under the electrojet) | maps and profiles change by ≤ 0.12 % of the peak beyond 20 km of a step; within 20 km, $E_{\rm north}$ across a step changes by up to 21 % (the step corners are singular) |
| One row of shelf water instead of two | ≤ 0.01 % of the peak beyond 20 km of a step; up to 25 % in $E_{\rm north}$ within 20 km |

Tests: `tests/test_shelf.py`, and the depth-slice tests in
`tests/test_fem25d_coupled.py`. The two convergence runs are one-off checks
(about 5 min), not part of the test suite.

## 7.3 Results

![Shelf: current maps](figures/fem_shelf25d_maps.png)

**Figure 7.1.** Depth-integrated earth current Re $\mathbf K$ under the
electrojet with a 100 km shelf: (a) over the deep ocean, 150 km beyond the
foot of the slope; (b) over the coastline; (c) 300 km inland. Colour:
$|{\rm Re}\,\mathbf K|$; arrows: its direction. White lines: the coastline
(solid), the shelf edge (dashed) and the foot of the slope (dotted). (d) The
bathymetry, and where the electrojet is in (a)–(c).

![Shelf: sea-floor field profiles](figures/fem_shelf25d_profiles.png)

**Figure 7.2.** $|\mathbf E|$ at the top of the solid earth (the sea floor,
or the ground on land) across the shelf: (a–c) $E_{\rm east}$ on the
electrojet's midplane, (d–f) $E_{\rm north}$ at its end ($y$ = 500 km).
Black: the 100 km shelf. Dashed: the step coast of §5.9. Shading: the shelf
water (light) and the slope and deep ocean (dark). Columns within 2 km of a
step are left out; the field there is singular.

![Shelf: sections](figures/fem_shelf25d_sections.png)

**Figure 7.3.** North–depth sections through the shelf: (a–c) Re
$J_{\rm east}$ on the midplane, (d–f) Re $J_{\rm north}$ at the electrojet's
end. Symmetric log colour scale. Black: the sea floor. Dashed: the PV98 layer
boundaries at 20 and 50 km. Dotted: $\delta^*$ = 114 km. Depth on a
square-root scale. ⊙: the electrojet, its current flowing toward the reader.

![Shelf: depth of the current](figures/fem_shelf25d_depth.png)

**Figure 7.4.** Where the current flows in depth across the coast, with the
coastline under the electrojet: $z_{50}$ (thick) and $z_{90}$ (thin), the
depths above which 50 % and 90 % of $\int|J|\,dz$ lies in each column. (a)
$|J_{\rm east}|$ on the midplane; (b) the horizontal current at the
electrojet's end (largest over a cycle). Black: the 100 km shelf. Dashed: the
step coast. Shading: the shelf model's sea water.

What the shelf changes (numbers for $I_0$ = 1 MA, from the script's report):

- **The shelf floor sees nearly the land field.** 200 m of sea water is 0.04
  skin depths and screens little. With the coastline under the electrojet,
  the largest field on the shelf floor is 2.0 V/km, against 2.1 V/km on land.
  On the deep-ocean floor it is 0.07 V/km. A cable on the shelf therefore
  sees fields like a land line, and the drop to deep-ocean values comes at
  the shelf edge, not at the coastline. Over the step coast the largest
  sea-floor field is 0.45 V/km, next to the wall.
- **The shelf does not hold the current.** Mid-shelf, under the electrojet,
  half the current flows above 12 km and 90 % above 140 km (Figure 7.4). The
  current goes through the shelf water into the crust and the conductive
  half-space below 50 km, as on land ($z_{50}$ = 90 km, $z_{90}$ = 210 km,
  300 km inland). Under the deep ocean it stays in the water: $z_{50}$ =
  2.1 km and $z_{90}$ = 4.0 km.
- **The sea's share of the return beneath the electrojet.** Within 1000 km
  of the midplane the westward current is $-0.42\,I_0$ with the shelf and
  $-0.43\,I_0$ with the step coast. The sea carries 40 % of it with the shelf,
  against 72 % with the step coast. With the electrojet over the deep ocean
  the sea carries 98 % either way; with it 300 km inland, 2–3 %.
- **Current across the coastline** (east half, real part): $-0.033\,I_0$ with
  the shelf against $-0.093\,I_0$ for the step coast, with the coastline under
  the electrojet. It is unchanged in the other two positions ($-0.21$ and
  $+0.195\,I_0$; §5.8 gives $-0.21$ and $+0.19$). With the coastline under
  the electrojet, the thin shelf water carries less current to the shore.

## 7.4 Shelf width

![Shelf width sweep](figures/fem_shelf25d_width.png)

**Figure 7.5.** Shelf width, with the coastline under the electrojet and the
same 50 km slope (0 km: the slope starts at the coastline). Dashed: the step
coast of §5.8. (a) The sea's share of the westward (return) current within
1000 km of the midplane. (b) The largest field over a cycle at the top of the
solid earth on the shelf, the slope and land (beyond 2 km of any step).
(c) The current crossing the coastline from land into the sea over the east
half ($y > 0$), real part.

| Shelf width | Sea's share of the return | Largest $\lvert\mathbf E_h\rvert$ (V/km): shelf / slope / deep-ocean floor / land | Current into the sea, $y>0$ ($I_0$) |
|---|---|---|---|
| step coast | 72 % | – / – / 0.45 / 1.42 | 0.093 |
| 0 (slope only) | 66 % | – / 1.09 / 0.18 / 1.58 | 0.078 |
| 50 km | 51 % | 1.83 / 0.98 / 0.12 / 1.97 | 0.044 |
| 100 km | 40 % | 2.02 / 0.67 / 0.07 / 2.09 | 0.033 |
| 200 km | 32 % | 2.04 / 0.23 / 0.02 / 2.10 | 0.032 |

The wider the shelf, the less of the return current the sea carries, and the
more the coast looks like land. Most of the change comes within the first
50–100 km of shelf. The total return beneath the electrojet hardly changes
($-0.42$ to $-0.43\,I_0$). On land, the field near the electrojet grows by
up to 50 % (1.42 → 2.10 V/km): the sea no longer draws the current away. The
deep-ocean floor field drops twentyfold, because the deep water moves away
from the electrojet.

## 7.5 The CIM at a coast

Code: `src/electrojet_cim/local.py`; figure and table:
`scripts/make_local_cim_figures.py` (about 1 min, from the FEM caches of §5.9
and §7.3). Tests: `tests/test_local.py`.

The CIM of §3 is exact for no real earth: it replaces the earth's response
to every wavenumber by the plane wave's. At a coast it is also used with the
image depth $p$ of the column under each point, as if that column extended
sideways for ever. Two local (1-D) approximations separate the two errors:

- **local 1-D exact**: the exact layered solution (§3) for the column under
  each point (sea water, then PV98), at the sea floor;
- **local-p CIM**: the CIM with that column's $p$, carried down to the sea
  floor by the plane wave's $E(d)/E(0)$.

"Local exact vs FEM" is then the **coast effect**, the lateral coupling a 1-D
model leaves out. "Local CIM vs local exact" is the **CIM's own error**.

![Local approximations vs FEM](figures/local_cim_profiles.png)

**Figure 7.6.** The field at the top of the solid earth across the coast,
with the coastline under the electrojet: (a, b) $E_{\rm east}$ on the
midplane, (c, d) $E_{\rm north}$ at the electrojet's end. Left: the step
coast; right: the 100 km shelf. Black: the coupled 2.5-D FEM. Dashed: local
1-D exact. Dotted: local-p CIM. The two local curves lie on top of each
other almost everywhere; both miss the FEM near the coast.

**Table 7.1.** Largest differences along the two profiles within 600 km of
the coastline (beyond 2 km of any step), as a percentage of the FEM's
largest value along that profile. $w_{10}$: distance from the coastline
beyond which the local exact field is within 10 % of the FEM, on each side.
Relative errors use $\max(|E_{\rm FEM}|, 5\,\%$ of the peak$)$, so zeros of
the field do not count.

| Case | Local exact vs FEM, midplane / end | Local CIM vs FEM | CIM's own error | $w_{10}$ sea / land, midplane (km) | $w_{10}$ sea / land, end (km) |
|---|---|---|---|---|---|
| Step coast, electrojet 300 km offshore | 77 / 66 % | 74 / 66 % | 3.9 / 0.4 % | 160 / 511 | 140 / 292 |
| Step coast, electrojet over the coast | 129 / 98 % | 132 / 98 % | 2.8 / 1.6 % | 73 / 552 | 92 / 202 |
| Step coast, electrojet 300 km inland | 3 / 68 % | 3 / 68 % | 1.6 / 0.7 % | 62 / 71 | 152 / 332 |
| 100 km shelf, electrojet over the deep ocean | 108 / 71 % | 105 / 70 % | 12 / 1.0 % | 156 / 521 | 200 / 292 |
| 100 km shelf, electrojet over the coast | 32 / 56 % | 34 / 56 % | 4.3 / 4.3 % | 212 / 402 | 272 / 112 |
| 100 km shelf, electrojet 300 km inland | 9 / 68 % | 10 / 67 % | 1.6 / 0.7 % | 136 / 81 | 160 / 332 |

**Adjustment distance** $\sqrt{SR}$ (Ranganayaki & Madden 1980) of each
column: $S$ is the conductance of its conductive top, $R$ the resistance of
the resistive layers below it, down to the conductive half-space at 50 km.

| Column | $S$ (S) | $R$ (Ω m²) | $\sqrt{SR}$ (km) |
|---|---|---|---|
| land (PV98, top 20 km) | 200 | $6.0\times10^7$ | 110 |
| shelf, 200 m of sea water | 667 | $6.2\times10^7$ | 203 |
| deep ocean, 4 km | 13 333 | $6.2\times10^7$ | 906 |

What it shows:

- **The CIM is not the problem.** With the right column, the CIM is within
  0.4–4.3 % of the exact 1-D field in every case but one. The exception is
  12 % on the shelf just inside the shelf edge, 200 km from an electrojet
  over the deep ocean: a thin conductive layer on resistive crust, where the
  plane-wave image is least accurate (compare Case A, §3.4).
- **The 1-D assumption is.** Near a coast both local approximations miss
  the FEM by 56–132 % of the peak. The 2.5-D model is needed within
  $w_{10}$ = 60–270 km of the coastline at sea and 70–550 km on land. The
  largest misses are $E_{\rm north}$ (across the coast) on land near the
  shore, where the FEM field is 2–60 times the local one, and $E_{\rm east}$
  on land beside the coast. There the local field is 2–3 times the FEM's,
  because the sea draws current away.
- **A shelf softens the coast.** With the coastline under the electrojet the
  midplane miss falls from 129 % (step) to 32 % (100 km shelf): the shelf
  grades the conductance from land to deep ocean.
- **$\sqrt{SR}$ does not predict $w_{10}$ at 300 s.** At sea $w_{10}$
  (60–270 km) is far below the deep ocean's 906 km, and on land it reaches
  550 km, five times land's 110 km. The adjustment distance is a
  direct-current scale. At 300 s the conductive half-space below 50 km is
  little more than one skin depth down ($\delta$ = 62 km in 50 Ω m), which
  probably limits how far the sea's current leaks, and the electrojet's own
  field reaches far inland. The adjustment distance is the right order of
  magnitude only for the shelf (203 km against $w_{10}$ = 110–270 km).

## 7.6 A real coast: the US Atlantic margin

Code: `src/electrojet_cim/thin_sheet.py` (solver) and
`src/electrojet_cim/bathymetry.py` (map and data); figure:
`scripts/make_atlantic_figures.py` (about 10 min; `--check` runs the
comparison with the FEM). Tests: `tests/test_thin_sheet.py` and
`test_thin_sheet_matches_the_fem_over_a_shelf` in `tests/test_shelf.py`.

A real margin is not straight, and its shelf changes width along it: about
140 km off Long Island and Nantucket, 46 km off Cape Hatteras (to the 200 m
depth contour, from the data below). The 2.5-D FEM cannot follow
it. A thin-sheet model can.

**Model.**

- **The sea is a thin sheet** at the surface of the PV98 earth, of
  conductance $S = d/\rho_w$, with $d$ the water depth (Price 1949; Vasseur &
  Weidelt 1977). On land and in lakes $S$ = 0. Lakes whose beds lie below sea
  level (the Great Lakes) are fresh water, about as resistive as the crust.
- **Both ways the sea's current closes.** It circulates in the sheet, and
  where $S$ changes it leaks through the sea floor into the earth below. The
  leakage goes through the exact layered earth (its TM impedance), not
  through an assumed resistive layer.
- **Solved** as an integral equation on a periodic grid, in the
  contracting form of Pankratov et al. (1995) and Singer (1995), by GMRES with
  FFTs. The grid has 2048 × 2048 cells of 5 km (period 10 240 km); the solve
  takes 226 iterations and 10 min.
- **Bathymetry:** NOAA's ETOPO1 relief, 1 arc-minute (Amante & Eakins 2009),
  for 25–55°N, 95–45°W. The first run fetches it from NOAA's ERDDAP server
  into the git-ignored `data/` folder. The model grid is an azimuthal
  equidistant map centred on the electrojet.
- **Electrojet:** as everywhere, aligned geographic east–west and centred at
  40°N, 72.5°W, over the shelf south of Long Island. Its west end lies over
  Pennsylvania and its east end beyond the shelf edge.
- **Planes:** as in Fig. 6.1, each plane shows all the earth current below
  it. At $z$ = 0 that current is divergence-free and its streamlines are
  exact. Deeper, part of the current crosses the plane vertically where the
  sea leaks into the earth. That part has no streamlines, so the lines show
  the circulating (curl) part of the current below the plane.

**Validation.**

| Check | Result |
|---|---|
| A uniform sheet: the iteration vs its closed form, for background sheets of 1 to $10^4$ S | to $10^{-7}$ of the peak (the solver tolerance) |
| A uniform 200 m sea: the thin sheet vs a real 200 m layer of sea water (exact layered solution) | $E$ within 0.27 % of the peak; all the earth current within 0.11 % |
| A uniform 4 km ocean, as above | $E$ off by 41 % (4 km is 0.8 skin depths of sea water at 300 s); all the earth current within 1.1 % |
| The 100 km shelf of §7.1, coastline under the electrojet: streamlines vs the 2.5-D FEM at $z$ = 0 (5 km cells, period 5 120 km) | within 1.4 % of the peak (226 kA), as far from the coast as near it |
| The same, below $\delta^*$ and $2\delta^*$ | within 7.0 % of the peak (20 and 8.5 kA). The deep streamlines are approximate in both models, because current crosses the plane: the FEM's own streamlines give its current along the electrojet only to 10 % and 16 % of the peak |
| The same: the current west under the electrojet, and the sea's share of it | 409 kA (417 kA with a 10 240 km period) against 420 kA; 39.6 % against 40.5 % |
| Cells of 2.5 km instead of 5 km; a period of 10 240 km instead of 5 120 km | the differences change by at most 0.5 % of the peak; the longer period brings the difference at $z$ = 0 from 1.4 % to 1.0 % |

So the thin sheet gives the current of a 4 km ocean well, but not the field
at its floor. For sea-floor fields under deep water, use the FEM (§5.9,
§7.3).

![The return current over the US Atlantic margin](figures/concept_3d_atlantic.png)

**Figure 7.7.** The return current over the US Atlantic margin, from Cape
Hatteras (lower left) to Nova Scotia (upper right), drawn as Fig. 6.1. Top:
the electrojet (1 MA east), its field-aligned currents and the equivalent
return in the ionosphere, 100 kA between dashed arcs. Below: all the earth
current below each plane. At $z$ = 0, 25 kA between lines, over land
(beige), shelf shallower than 200 m (palest blue), slope to 2 km and ocean
deeper than 2 km (darkest), with the coastline and the 200 m depth contour.
Below $\delta^*$ (114 km) and $2\delta^*$ (227 km), 2.5 kA between lines,
ten times finer. Planes 2200 km east–west by 1800 km north–south; vertical
scale exaggerated nine times.

What it shows, under the middle of the electrojet (between the centres of the
two surface loops):

- **The return stays at the surface.** 415 kA flows west at $z$ = 0, and
  the sea carries 37 % of it. Below $\delta^*$ only 22 kA (5.3 %) flows west.
  Below $2\delta^*$, 11 kA (2.6 %) flows east, phase-reversed. This is the
  same picture as for the straight shelf: 417 kA in the thin sheet, 40 % in
  the sea.
- **At the surface the loops shift east,** towards the half of the
  electrojet that is over the sea: their centres lie 65 km east of its
  middle. The loop on the ocean side is the stronger one (222 kA against
  196 kA), as over the straight shelf.
- **Deeper, the loops shift west, under the land.** Below $\delta^*$ their
  centres lie 225–250 km west of the middle, under the half of the electrojet
  that is over land; over the straight shelf they stay under the middle.
  Probably, where there is no sea water to carry the return near the surface,
  more of it flows deep.

References for §7.6:

- Amante, C. & Eakins, B. W. (2009). ETOPO1 1 arc-minute global relief
  model: procedures, data sources and analysis. NOAA Technical Memorandum
  NESDIS NGDC-24.
- Pankratov, O. V., Avdeev, D. B. & Kuvshinov, A. V. (1995). Electromagnetic
  field scattering in a heterogeneous Earth: a solution to the forward
  problem. Izvestiya, Physics of the Solid Earth, 31, 201–209.
- Price, A. T. (1949). The induction of electric currents in non-uniform thin
  sheets and shells. Quarterly Journal of Mechanics and Applied Mathematics,
  2, 283–310.
- Singer, B. Sh. (1995). Method for solution of Maxwell's equations in
  non-uniform media. Geophysical Journal International, 120, 590–598.
- Vasseur, G. & Weidelt, P. (1977). Bimodal electromagnetic induction in
  non-uniform thin sheets with an application to the northern Pyrenean
  induction anomaly. Geophysical Journal of the Royal Astronomical Society,
  51, 669–690.

## 7.7 Limits

- The shelf of §7.1–7.5 is generic: no sediments, a straight coastline along
  the electrojet, one period (300 s). A coast at an angle to the electrojet
  needs §7.6 or 3-D.
- The slope is a staircase. Its corners are singular for the field across
  them, so values within 2 km of a step are left out of every maximum quoted.
- The thin sheet of §7.6 is thin. It gives the current of a 4 km ocean to
  about 1 %, but not the field at its floor. It has one electrojet position,
  aligned geographic east–west; land is the uniform PV98 earth (no sediments,
  no lateral changes in the crust). The map repeats with the grid's period,
  and beyond the data box (25–55°N, 95–45°W) it continues the box's edges.
