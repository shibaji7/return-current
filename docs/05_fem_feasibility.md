# 5. Finite-element modelling: a feasibility study

[← 4. Literature](04_literature.md) · [Contents](README.md) · [6. Depth structure →](06_depth_structure.md)

**Question.** Can finite elements (FEM) in 1-D and 2-D tell us where the
return current of an ionospheric electrojet flows, beyond what the plane-wave
analysis (§1–2) and the complex-image method (CIM, §3) already give?

**Short answer.** Yes for 2-D, with a clear division of labour:

- For a **layered earth**, FEM adds nothing new. It reproduces the exact
  solution to 0.1–0.3 % and confirms three exact results. The earth carries
  the **complete** return current $-I$. Its depth centroid is exactly $p$. It
  is spread laterally with a $1/y^2$ tail (half within ≈ 140–590 km, 90 %
  within ≈ 0.6–1.7 Mm).
- For **lateral structure**, where neither the plane-wave nor the CIM picture
  applies, FEM is the tool. At an ocean–continent coast the total is still
  $-I$, but the ocean captures 89 %, 63 % and 19 % of it for an electrojet
  300 km offshore, over the coast, and 300 km inland. Without the coast, the
  same 4 km strip carries 1–4 % (real parts).
- In the 2-D geometry, Fukushima's theorem makes field-aligned currents
  invisible to the earth (§5.6). A finite U-shaped electrojet is 3-D, but
  over a layered earth it splits into independent 2-D problems, one per
  wavenumber along the electrojet (2.5-D). With the same FEM code this
  reproduces the ground-current map of §3.5 (Figure 3.2) to 0.35 % (§5.7).
- Over a **straight coast parallel to a finite electrojet**, current crosses
  the coast and the TE and TM modes couple. A coupled 2.5-D form, with two
  unknowns per node, takes about 1 min per case (§5.8). With the 1000 km
  electrojet 300 km offshore, over the coast or 300 km inland, the ocean
  carries 98 %, 72 % or 3 % of the return current under it (89 %, 63 % and
  19 % for an infinite electrojet). Near the electrojet's ends, 0.1–0.2 $I_0$
  crosses the coastline.
- The same model gives the **electric field at the sea floor** (§5.9). The
  ocean screens it to a sixteenth of the field on land under the
  electrojet. Where current crosses the coast, the field across the
  coastline is 2.6–2.8 times larger on land near the shore. An infinite
  electrojet has no such field and overestimates the sea-floor field along
  the coast by 1.3–2.3 times.

Code: `src/induction_fem/` (`fem1d.py`, `fem2d.py`, `fem25d.py`,
`fem25d_coupled.py`, and `reference.py`, the independent analytic
references). Tests: `tests/test_fem1d.py`, `tests/test_fem2d.py`,
`tests/test_fem25d.py`, `tests/test_fem25d_coupled.py` (62 tests, about
30 s). Scripts: `scripts/fem_feasibility.py` (about 1 min; tables in
`outputs/fem/fem_summary.md`), `scripts/make_fem_electrojet_figures.py`
(§5.7, about 25 s), `scripts/make_fem_coast_figures.py` (§5.8, about
5 min) and `scripts/make_fem_seafloor_figures.py` (§5.9, about 5 min).

*Conventions.* As in §1: $e^{+i\omega t}$, $z$ positive down,
quasi-static, $\mu=\mu_0$. The line current $I$ flows along $+x$ at height
$h$ above $y = y_s$, and profiles run across it in $y$. (§3 uses PV98's axes,
with the electrojet along $y$.) Faraday's law for $\mathbf E = E_x\hat{\mathbf x}$
gives $\partial_z E_x = -i\omega B_y$ and $\partial_y E_x = i\omega B_z$. All
examples use $h$ = 110 km, $I$ = 1 MA and $T$ = 300 s, with 3600 s where
stated.

## 5.1 Equations, weak forms and meshes

**1-D, horizontal wavenumber $k \ge 0$ (TE).** On $0\le z\le z_{\max}$,

```math
-E'' + \left(k^2 + i\omega\mu_0\sigma(z)\right)E = 0,\qquad
E'(0) = -i\omega\mu_0 H_0,\qquad E'(z_{\max}) = -\Gamma_N E(z_{\max}),
```

where $\Gamma_j=\sqrt{k^2+i\omega\mu_0\sigma_j}$. The Robin condition is exact
for $z_{\max}$ inside the basal half-space. The weak form is: find $E$ with

```math
\int_0^{z_{\max}}\! v'E' + (k^2+i\omega\mu_0\sigma)\,vE\,dz + \Gamma_N v(z_{\max})E(z_{\max}) = i\omega\mu_0 H_0\,v(0)\quad\forall v .
```

The elements are P1 or P2 Lagrange, with a vertex on every interface and
about 10 elements per decay length $1/\mathrm{Re}\,\Gamma_j$, growing
geometrically in the half-space; the default mesh has 14–16 elements. The
outputs are $E$, $J=\sigma E$, $H$ (from the integrated Ampère form),
$C(k)=-E(0)/E'(0)$ (so $p = C(0)$), the running current and the depth
centroid. No Dirichlet condition is imposed, so $v\equiv1$ is a test function.
At $k=0$ the discrete total current therefore equals $H_0$ to round-off. That
makes it a consistency check, not a convergence check.

**2-D, E-polarization.**

```math
\nabla^2 E_x - i\omega\mu_0\sigma(y,z)E_x = i\omega\mu_0 I\,\delta(y-y_s)\,\delta(z+h),
\qquad
\int\nabla v\cdot\nabla E_x + i\omega\mu_0\!\int\sigma vE_x = -i\omega\mu_0 I\,v(y_s,-h).
```

The air has $\sigma = 0$, and $E_x=0$ on an outer box: $|y|\le R$, height $R$
into the air and depth $R$ into the earth. Bilinear (Q1) elements sit on a
tensor-product mesh with a node at the source and mesh lines at $z=0$ and at
every layer, ocean and coast boundary. The base spacing is $\delta/4$ at the
surface and interfaces ($\delta$ the smallest adjacent skin depth; $\le h/20$
at the surface), $\delta/8$ at a coast, $h/40$ at the source and ≤ 10 km for
$|y|\le 1200$ km. Elements then grow by about 20 % each out to $R = 10^5$ km.
The production mesh bisects this once: about 130 000 unknowns, solved by
sparse LU (`scipy` `spsolve`) in 0.6 s.

**References (`reference.py`, independent of the FEM code).** $C(k)$
comes from the layered recursion $C_N=1/\Gamma_N$,
$C_j=[\Gamma_jC_{j+1}+\tanh\Gamma_jd_j]/(\Gamma_j[1+\Gamma_jC_{j+1}\tanh\Gamma_jd_j])$.
The *exact* surface fields of the line current are then

```math
\hat E_x(k,0) = -i\omega\mu_0 I\,e^{-|k|h}\frac{C}{1+|k|C},\qquad
\hat B_y(k,0) = -\frac{\mu_0 I\,e^{-|k|h}}{1+|k|C},\qquad
E_x(y,0)=\frac1\pi\int_0^\infty \hat E_x\cos ky\,dk ,
```

evaluated by Gauss–Legendre quadrature after subtracting the CIM spectrum in
closed form. The **CIM** (Thomson & Weaver 1975; Boteler & Pirjola 1998) gives
$E_x(y,0)=-i\omega\frac{\mu_0I}{2\pi}\ln(r_{\rm img}/r_{\rm src})$, with
$r_{\rm src}^2=y^2+h^2$ and $r_{\rm img}^2=y^2+(h+2p)^2$. It is the exact
formula with $C(k)$ replaced by $\tanh(kp)/k$.

*Sign checks.* A current along $+x$ gives $B_y<0$ beneath it. As
$\rho\to0$, $E_x\to0$ and $B_y\to-\mu_0Ih/[\pi(y^2+h^2)]$ (doubled). As
$\rho\to\infty$, only the primary field remains. $B_z$ from the sine transform
equals $\partial_yE_x/(i\omega)$ to $5\times10^{-5}$ (limited by the finite
difference). The direct and CIM-subtracted integrals agree to $2\times10^{-15}$.
All of these are tested in `tests/test_fem2d.py`.

## 5.2 Validation

**1-D at $k = 0$ against `return_current` (default meshes).** P2 errors in
$p$, in $E(z)$ (maximum, relative), in $J$ on both sides of the interface,
and in the running current $\int_0^zJ\,dz'$ against Ampère's $H_0-H(z)$ are
all ≤ $2.3\times10^{-6}$ for Cases A, B and C at 300 s and 3600 s. P1 errors
are about $10^{-3}$. The depth centroid equals $p$ to the same accuracy. For
PV98 at 300 s, FEM and recursion both give $p$ = 56.76 − 42.08i km (PV98
quote 57 − 42i km). At $k>0$, $C(k)$ agrees with the recursion to
≤ $10^{-6}$ for $kh$ = 0.1, 1 and 10, for all four earths. Under nested
bisection (PV98 and A, $k=0$ and $1/h$) the observed orders are exactly the
theoretical ones: P1 gives 2.00 in $C(k)$, nodal $E$ and $L^2$; P2 gives 4.00
in $C(k)$ and nodal $E$ (superconvergence) and 3.00 in $L^2$.

**2-D against the exact integral**, as $\max|X-X_{\rm exact}|/\max|X_{\rm exact}|$
over $|y|\le1000$ km:

| Earth | $T$ (s) | $p$ (km) | FEM $E_x$ | FEM $B_y$ | FEM $B_z$ | CIM $E_x$ | CIM $B_y$ | CIM $B_z$ |
|---|---|---|---|---|---|---|---|---|
| A (10 over 3000 Ω m) | 300 | 6.2 − 35.3i | 0.11 % | 0.06 % | 0.29 % | **12 %** | **5.6 %** | **31 %** |
| B (3000 over 10 Ω m) | 300 | 112.1 − 17.8i | 0.04 % | 0.07 % | 0.24 % | 0.11 % | 0.10 % | 0.25 % |
| C (100 Ω m) | 300 | 43.6 − 43.6i | 0.06 % | 0.06 % | 0.28 % | 1.7 % | 1.3 % | 4.7 % |
| PV98 | 300 | 56.8 − 42.1i | 0.08 % | 0.06 % | 0.27 % | 1.1 % | 0.95 % | 3.1 % |
| A | 3600 | 78.1 − 342.3i | 0.02 % | 0.08 % | 0.21 % | **13 %** | **11 %** | **27 %** |
| B | 3600 | 147.1 − 48.3i | 0.07 % | 0.07 % | 0.23 % | 0.18 % | 0.15 % | 0.36 % |
| C | 3600 | 151.0 − 151.0i | 0.04 % | 0.08 % | 0.22 % | 2.5 % | 2.2 % | 5.1 % |
| PV98 | 3600 | 142.6 − 110.2i | 0.04 % | 0.07 % | 0.22 % | 1.4 % | 1.3 % | 3.0 % |

The FEM converges at second order: PV98 $E_x$ errors are 0.31 %, 0.077 % and
0.020 % on three nested meshes. $B_z$ is a numerical $y$-derivative and is
about 3× less accurate than $E_x$. The CIM is good to a few percent, except
for **Case A, a thin conductor over a resistor**. There the CIM kernel
$\tanh(kp)/k$ departs from the true $C(k)$ for $k\gtrsim 1/h$ (Figure 5.1b,
c). With $p$ nearly imaginary, the kernel even has a pole near
$k\approx\pi/(2|\mathrm{Im}\,p|)$. This agrees with the finite-electrojet
comparison in §3.4, where Case A was also the outlier.

![1-D FEM convergence and the C-response](figures/fem_1d_validation.png)

**Figure 5.1.** (a) Relative error of $C(k)$ from the 1-D FEM versus element
size, PV98, $T$ = 300 s: P1 converges at order 2 and P2 at order 4, at $k=0$
and $k=1/h$. (b, c) $C(k)$ from the recursion (lines) and the FEM (circles),
with the kernel $\tanh(kp)/k$ that the CIM implicitly uses (dashed), for Case
A and PV98. The source weights wavenumbers up to about $1/h$ (dotted line).

![Surface fields: FEM, exact, CIM](figures/fem_2d_surface_fields.png)

**Figure 5.2.** Surface $E_x$, $B_y$ and $B_z$ of a 1 MA line current at
110 km, $T$ = 300 s: real (blue) and imaginary (orange) parts. Lines: exact
wavenumber integral; circles: 2-D FEM; dashed: CIM. (a–c) PV98, where all
three agree. (d–f) Case A, where only the FEM matches the exact solution.

## 5.3 Where the return current flows (layered earth)

**The earth returns all of the current.** In the wavenumber domain, Ampère's
law at $k=0$ is the plane-wave relation of §1.3:
$\int_0^\infty\hat J(0,z)\,dz=\hat H_y(0,0)=\int H_y(y,0)\,dy=-I$. The last
step is the $k\to0$ limit of $\hat B_y(k,0)$ above. So
$\iint J\,dy\,dz=-I$ for **any** layered earth and any period. A heuristic
argument suggests the same with lateral structure: any net current
$I+I_{\rm earth}$ would make a $1/r$ field, and that field could not
penetrate a conducting earth at depth. We have no proof for a laterally
varying earth, but the coast results in §5.4 confirm it numerically.

**Depth.** Integrating over $y$ selects the $k=0$ component, which is
exactly the plane-wave solution with $H_0=-I$. Two results follow without
approximation:

- the depth centroid $\iint zJ/\iint J$ equals $p$ (§1.6), so the in-phase
  return current is centred at depth $\mathrm{Re}\,p$. In the CIM this is the
  depth of the perfect-conductor plane, not that of the image current at
  $h+2p$;
- each layer carries the plane-wave share $I_1/H_0$ of the total.

**Lateral spread.** For small $k$,
$\hat K(k)=\int\hat J\,dz=-I[1-|k|(h+p)]+O(k^2)$, so
$K(y)\to-I(h+p)/(\pi y^2)$ far from the source. This tail is heavy: the
fraction beyond $|y|>Y$ decays only as $(2/\pi)(h+p)/Y$. The CIM's
perfect-conductor sheet at depth $p$ carries
$K_{\rm CIM}=-(I/\pi)(h+p)/[y^2+(h+p)^2]$. It has the same tail and matches
the true $K(y)$ to 4 % of the peak for PV98 (Figure 5.3b, c).

| Earth | $T$ (s) | FEM $I_{\rm earth}/(-I)$ | FEM centroid (km) | $p$ (km) | $Y_{50}$ (km) | $Y_{90}$ (km) | top-layer share: FEM / plane wave |
|---|---|---|---|---|---|---|---|
| A | 300 | 0.9986 + 0.0004i | 6.12 − 35.34i | 6.16 − 35.34i | 141 | 638 | 0.924 + 0.072i / 0.925 + 0.071i |
| B | 300 | 0.9974 + 0.0002i | 112.04 − 17.81i | 112.08 − 17.80i | 223 | 1403 | 0.014 + 0.055i / 0.014 + 0.055i |
| C | 300 | 0.9982 + 0.0005i | 43.56 − 43.58i | 43.59 − 43.59i | 166 | 970 | 0.114 + 0.102i / 0.114 + 0.102i |
| PV98 | 300 | 0.9980 + 0.0005i | 56.71 − 42.08i | 56.76 − 42.08i | 176 | 1055 | 0.216 + 0.249i / 0.217 + 0.250i |
| PV98 | 3600 | 0.9970 + 0.0013i | 142.58 − 110.22i | 142.64 − 110.23i | 303 | 1596 | 0.048 + 0.058i / 0.048 + 0.058i |

$Y_{50}$ and $Y_{90}$ are the half-widths $|y-y_s|<Y$ that hold 50 % and 90 %
of the in-phase return current (exact). In the FEM, the return fraction within
$|y|<Y$ agrees with the exact value to $10^{-4}$ (0.348, 0.793 and 0.895 at
110, 500 and 1000 km for PV98).

**Why the FEM total is 0.998, not 1.** The $E=0$ box is a perfect conductor,
and its walls carry part of the return current. The deficit follows
$1-I_{\rm earth}/(-I) = c\,(h+p)/R$ with $c$ = 1.176 for every earth and
height tested: A, B and PV98 at $h$ = 55, 110 and 220 km, and C at 110 km.
At scales $\gg\delta$ the earth acts as a perfect conductor at depth $p$, as
in the CIM. $c$ should then be the harmonic measure of the walls seen from
height $h+p$ in the $2R\times R$ air rectangle,
$c = 1+2\sum_{n\,\rm odd}(-1)^{(n-1)/2}[\coth(n\pi/2)-1] = 1.180$. That is
within 0.4 % of the measured value; the small difference is not yet
explained. Unlike the exponential depth truncation of §1.7, this lateral
truncation error is algebraic. Richardson extrapolation in $1/R$ recovers
$-I$ to $10^{-7}$. Local surface fields are much less sensitive: a 5000 km
box already gives them to 0.4 %.

![Return current under a line current](figures/fem_return_current.png)

**Figure 5.3.** PV98, $T$ = 300 s. (a) In-phase current density
$\mathrm{Re}\,J_x$ (2-D FEM). The return current flows mostly in the 50 Ω m
half-space and the 100 Ω m top layer, centred at $\mathrm{Re}\,p$ = 57 km.
(b) Depth-integrated current $K(y)$: exact (lines), FEM (circles), CIM
perfect-conductor sheet (dashed). (c) Fraction of $-I$ within $|y|<Y$; the
dotted lines mark 50 % and 90 %. (d) Deficit of the FEM total versus box
half-width $R$ for all four earths.

## 5.4 What FEM adds: an ocean–continent coast

An ocean of 0.3 Ω m and 4 km depth (skin depth 4.8 km at 300 s) replaces the
top 4 km of the PV98 earth for $y<0$. Both surfaces are at $z = 0$, and the
deeper layers are unchanged. The line current is placed at $y_s$ = −300, 0
and +300 km. "Share" means the fraction of the total earth current. The no-coast
reference is 1-D PV98 on the same mesh.

| $T$ (s) | $y_s$ (km) | $I_{\rm earth}/(-I)$ | ocean share | same region, no coast | centroid (km) | $\Delta E_x$ vs no coast |
|---|---|---|---|---|---|---|
| 300 | −300 | 0.9986 + 0.0001i | **0.891** + 0.029i | 0.035 + 0.050i | 6.8 − 6.5i | 95 % |
| 300 | 0 | 0.9984 + 0.0002i | **0.626** − 0.008i | 0.022 + 0.029i | 22.9 − 15.6i | 93 % |
| 300 | +300 | 0.9981 + 0.0004i | **0.191** − 0.041i | 0.009 + 0.008i | 48.0 − 31.9i | 22 % |
| 3600 | −300 | 0.9985 + 0.0005i | **0.801** + 0.133i | 0.007 + 0.010i | 15.8 − 40.8i | 80 % |
| 3600 | 0 | 0.9981 + 0.0007i | **0.579** + 0.092i | 0.005 + 0.006i | 51.3 − 59.5i | 70 % |
| 3600 | +300 | 0.9974 + 0.0009i | **0.266** − 0.029i | 0.003 + 0.002i | 108.6 − 77.0i | 26 % |

For reference, a 1-D earth with the ocean everywhere puts 0.985 (300 s) and
0.883 (3600 s) of the return current in the ocean. $\Delta E_x$ is
$\max|E_x^{\rm coast}-E_x^{\rm 1D}|/\max|E_x^{\rm 1D}|$ over $|y|\le1000$ km.

- **The total is still $-I$.** The deficit is the same as for the layered
  earth, set by the box.
- **The ocean pulls in the return current.** Even with the source 300 km
  inland it carries 19 % (300 s) to 27 % (3600 s). Without the coast, the
  same strip carries about 1 %. At the coast itself, $E_x$ is continuous but
  $\sigma$ jumps by a factor of 333. The ocean edge therefore carries an intense current strip about one
  ocean skin depth wide (Figure 5.4b). Its field produces the sharp $B_z$
  anomaly (Figure 5.4d).
- **Surface $E_x$ is suppressed over the ocean**, 4–14 times, as expected.
  It is also reduced on land near the coast. 50 km inland it is 0.37, 0.64
  and 0.75 of the no-coast value for $y_s$ = −300, 0 and +300 km. With the
  source over the coast, the peak on land falls to 0.59 of the no-coast peak.
  $E_x$ is continuous across the coast, so the ocean drags it down over an
  adjustment distance on land.
- **Mesh convergence (one more bisection, 160k → 640k unknowns).** The
  ocean share changes by ≤ $9\times10^{-5}$, the total by $10^{-6}$ and
  surface $E_x$ by ≤ 0.2 %. Surface $B_z$ changes by 1.4 % at the coast node
  only. It converges at first order there (−4584, −4683, −4736 nT on three
  meshes), because $B_z$ has a cusp at the ocean–land–air corner. Away from
  the coast it converges at second order (0.07 %). A vertical-walled ocean is
  an idealisation; a real shelf will smooth the spike.

![Coast](figures/fem_coast.png)

**Figure 5.4.** Ocean (0.3 Ω m, 4 km, $y<0$) over PV98, $T$ = 300 s. (a)
$\log_{10}|J_x|$ for the source above the coast. (b) Depth-integrated
current, (c) surface $|E_x|$ and (d) surface $\mathrm{Re}\,B_z$ for
$y_s$ = −300, 0 and +300 km, with the coast (solid) and without it (1-D
PV98, dashed). The $B_z$ axis is clipped; the coast spikes reach −4.7 µT.

## 5.5 Costs and limits

- **2-D is cheap.** One frequency and one source position take about
  0.6 s with 130k unknowns (sparse direct LU, at most 4 BLAS threads). A
  period sweep or a moving source takes minutes. The mesh must have a node
  at the source and lines on every boundary, and must resolve the smallest
  skin depth at the surface, interfaces and coast.
- **Domain size.** Because of the $1/y^2$ tail, the total current converges
  only as $(h+p)/R$, so 1 % needs $R\approx120\,|h+p|$, about $2\times10^4$ km
  here. A flat earth $10^5$ km wide is purely a numerical device. With graded
  meshes, enlarging the box from 5000 km to $10^5$ km adds only 60 % more
  unknowns (20k → 32k on the coarse mesh). A far-field (dipole) boundary
  condition or infinite elements would remove the deficit; the Richardson
  extrapolation above already does.
- **What 2-D cannot do.** It covers only sources and structures invariant
  along $x$: the infinite electrojet over straight coasts, ridges or
  basins. The real electrojet is finite. Over a layered earth a finite
  electrojet costs one 2-D solve per wavenumber along it (2.5-D, §5.7:
  about 200 solves, 14 s). Over a coast parallel to it the TE and TM modes
  couple; the coupled form of §5.8 takes about 1 min.
- **Not yet done.** The comparison with Boteler & Pirjola (1998)'s
  published numbers is still missing; as in §3.6, we need the paper. Our
  CIM reference is their formula as we understand it. There is no
  stand-alone 2-D TM (B-polarization) solver. An ionospheric source excites no
  TM mode in 2-D (§5.6); under a finite electrojet TM enters through the
  coupled form of §5.8.

## 5.6 Fukushima in 2-D, and the 3-D outlook

Take field-aligned-current sheets closed by meridional Pedersen currents,
all invariant along $x$. They carry current only in the $y$–$z$ plane, which
is the TM mode, with $\mathbf B=B_x\hat{\mathbf x}$ only. Ampère's law gives
$\mu_0J_y=\partial_zB_x$ and $\mu_0J_z=-\partial_yB_x$, so $B_x$ is a stream
function of the current. The air between the ionosphere and the ground is
current-free and connected to infinity, so $B_x$ is constant there and
therefore zero. No vertical current crosses the insulating air, so inside
the earth $B_x=0$ on the surface and nothing is induced. This is the 2-D form
of Fukushima's (1976) theorem. In 2-D, the earth responds only to the
$x$-directed (electrojet or Hall) current, which is exactly the
E-polarization problem solved above.

A **finite** electrojet closed by field-aligned currents (PV98's U-current)
is therefore intrinsically 3-D. Over a layered earth it is nevertheless a
2.5-D problem, solved with the 2-D FEM in §5.7. The exact answer is also
available spectrally, via a 2-D Fourier transform over $(x,y)$, $C(k)$ and the
1-D TE transfer in depth (§3.3, `electrojet_cim/spectral.py`). A straight
coast parallel to a finite electrojet is still 2.5-D, but needs the coupled
TE–TM form (§5.8). A 3-D solver is needed only for a finite electrojet over
lateral structure that is not straight, such as a real coastline. That would
need:

- Nédélec edge elements, for example FEniCSx/dolfinx, MFEM or custEM, or a
  finite-volume code such as SimPEG or emg3d. Use an existing code; do not
  write one.
- A closed U-shaped wire source, so that no charges sit at open ends.
- A large, stretched air domain.
- Iterative solvers with preconditioners. Expect $10^6$–$10^7$ unknowns per
  frequency, which is far beyond 2-D cost.

## 5.7 The finite electrojet by 2.5-D FEM

The 2-D FEM above treats an infinite electrojet. The finite U-current of §3
is 3-D: $I_0$ = 1 MA flows east from $(0,-L/2)$ to $(0,L/2)$ at $h$ = 110 km,
with $L$ = 1000 km, closed by field-aligned currents. Over a layered earth it
still reduces to 2-D problems. This section uses PV98's axes, as §3 does:
$x$ north (across the electrojet), $y$ east (along it), $z$ down.

**Formulation.** By Fukushima's theorem only the divergence-free horizontal
equivalent current induces anything, and over a layered earth it excites
only the TE mode. Write $\mathbf E = \nabla\times(F\hat{\mathbf z})$, so that
$E_x=\partial_yF$ and $E_y=-\partial_xF$. Then

```math
\nabla^2F - i\omega\mu_0\sigma(z)F = i\omega\mu_0\,\psi(x,y)\,\delta(z+h),
```

where $\psi$ is the stream function of the equivalent current,
$\mathbf J=(\partial_y\psi,-\partial_x\psi)$. For the U-current,
$\psi=-(I_0/2\pi)\,\mathrm{sgn}(x)\,\alpha(x,y)$, where $\alpha$ is the angle
the electrojet subtends at $(x,y)$. Its Fourier transform along the electrojet
is

```math
\hat\psi(x;k_y) = -I_0\,\mathrm{sgn}(x)\,\frac{\sin(k_yL/2)}{k_y}\,e^{-|k_y||x|} .
```

Each wavenumber $k_y$ then gives a 2-D problem in $(x,z)$:

```math
\partial_x^2\hat F + \partial_z^2\hat F - \left(k_y^2 + i\omega\mu_0\sigma\right)\hat F = i\omega\mu_0\,\hat\psi(x;k_y)\,\delta(z+h).
```

This is the 2-D FEM of §5.1 with an extra mass term $k_y^2$ and a source
spread along the line $z=-h$. At $k_y=0$ only $E_y$ survives, and it is
exactly the E-polarization field of an infinite line current $I_0L$. The map
is the Fourier series over $k_y=2\pi m/P$, with period $P$ = 20 480 km along
the electrojet (the period of the spectral grid in §3). We use 209
wavenumbers up to $k_y=7/h$, each a 2-D solve with 32 000 unknowns: 14 s in
total. The closed form of $\hat\psi$ is checked against numerical quadrature
to $10^{-10}$ (`tests/test_fem25d.py`).

![Ground current from the 2.5-D FEM](figures/fem_ej_ground_current_pattern.png)

**Figure 5.5.** Figure 3.2 recomputed with the 2.5-D FEM: induced current
density at 10 km depth under the PV98 U-current, $T$ = 300 s. (a) Re
$\mathbf J$, (b) Im $\mathbf J$. The grid, colour levels and arrows are the
same as in Figure 3.2.

**Validation against the exact map.** Both maps are drawn by the same code
on the same 60 km grid.

| | Re $\mathbf J$ | Im $\mathbf J$ |
|---|---|---|
| Peak, exact / FEM (µA m⁻²) | 9.639 / 9.627 | 19.585 / 19.515 |
| Largest difference (% of peak) | 0.15 | 0.35 |
| Grid points in a different colour band | 14 of 1734 | 6 of 1734 |
| Largest difference in arrow direction | 1.4° | 1.4° |

The two maps cannot be told apart by eye (Figure 5.6).

- **The Re difference is a convention of the exact reference, not an FEM
  error.** It is almost uniform, at about 0.13 % of the peak. On the
  doubly periodic spectral grid of §3, the $k=0$ cell of the source has no
  unique value, because it depends on the direction in which $k\to0$. §3
  uses $I_0L/2$. With $I_0L$ instead, which matches the FEM's $k_y=0$
  term, the median difference falls to 0.005 % (refined mesh).
- **The Im difference is mesh error.** It sits along the electrojet, and
  one bisection of the mesh reduces it to 0.08 % (90 s).

A box ten times larger changes neither.

![FEM versus exact](figures/fem_ej_map_vs_exact.png)

**Figure 5.6.** (a, d) Exact map (Figure 3.2). (b, e) 2.5-D FEM (Figure 5.5).
(c, f) $|\mathbf J_{\rm FEM}-\mathbf J_{\rm exact}|$ as a percentage of the
peak. Top row: Re $\mathbf J$; bottom row: Im $\mathbf J$.

**Infinite versus finite electrojet.** The 2-D FEM of §5.1–5.3 gives the
infinite-electrojet counterparts of §3.5. Figure 5.7 shows the induced
current in the vertical plane across an infinite electrojet. Figure 5.8 and
the table compare its return current with that of the 1000 km electrojet
(real part of the earth current within $|x|<X$, divided by $I_0$).

| $T$ (s) | Infinite (2-D FEM), within 250 / 500 / 1000 / 3000 km | Finite, $L$ = 1000 km: most negative |
|---|---|---|
| 60 | −0.67 / −0.83 / −0.92 / −0.97 | −0.43 at 280 km |
| 300 | −0.60 / −0.79 / −0.90 / −0.97 | −0.38 at 340 km |
| 3600 | −0.42 / −0.68 / −0.84 / −0.95 | −0.27 at 560 km |

Under an infinite electrojet the earth eventually returns all of the current
(§5.3). Under the 1000 km electrojet at most about 40 % returns beneath it;
the rest closes through the end loops of Figure 5.5. The peak depth-integrated
current falls from −1.72 to −1.19 A m⁻¹. The imaginary parts nearly coincide:
the out-of-phase current stays close to the electrojet and barely depends on
its length.

![Earth current across an infinite electrojet](figures/fem_ej_cross_section.png)

**Figure 5.7.** Infinite electrojet (2-D FEM), PV98, $T$ = 300 s: (a) Re $J$
and (b) Im $J$ along the electrojet, in the vertical plane across it. Negative
values flow opposite to the electrojet. The dotted line marks 10 km, the depth
of Figures 3.2 and 5.5. The dashed line marks Re $p$ = 57 km. ⊙: the
electrojet, its current flowing toward the reader. The mesh is bisected twice
for smooth shading.

![Return current: infinite versus finite electrojet](figures/fem_ej_return_current.png)

**Figure 5.8.** (a) Depth-integrated current $K$ across the electrojet,
$T$ = 300 s: infinite electrojet (2-D FEM; black and grey) and the midpoint of
the 1000 km electrojet (exact; orange, as Figure 3.3a). (b) Earth current
within $|x|<X$ divided by $I_0$ (real part), for $T$ = 60, 300 and 3600 s:
infinite electrojet (2-D FEM; blue) and the 1000 km electrojet (exact; orange,
same line styles; Figure 3.3b). The FEM agrees with the exact infinite-line
solution to 0.01 % of the peak in (a) and to $10^{-4}$ in (b).

**Limits.** The scalar equation for $F$ needs a layered earth: the step
$\sigma\,\nabla\times(F\hat{\mathbf z})=\nabla\times(\sigma F\hat{\mathbf z})$ holds
only when $\nabla\sigma$ is vertical. Over a coast parallel to the
electrojet, current crossing the coast builds up charge and the TE and TM
modes couple. Each wavenumber then needs two unknowns, $E_y$ and $H_y$: the
standard coupled 2.5-D formulation, which §5.8 implements for a finite
electrojet over a straight coast, still at 2-D cost per wavenumber. A curved
coastline needs 3-D.

## 5.8 A finite electrojet over a straight coast: coupled 2.5-D

§5.4 put an infinite electrojet over a coast, and §5.7 a finite one over a
layered earth. This section combines them: the 1000 km U-current of §5.7
parallel to the coast of §5.4 (0.3 Ω m ocean, 4 km deep, replacing the top of
the PV98 earth). The coast runs east–west at $x=x_c$ with the ocean to the
south ($x<x_c$). Three positions are compared: the electrojet 300 km offshore
($x_c$ = +300 km), over the coastline ($x_c$ = 0) and 300 km inland
($x_c$ = −300 km). Axes are those of §5.7, and $T$ = 300 s.

**Why the scalar form fails.** Under a finite electrojet the earth current
has a component across the coast. At the coast $\sigma$ jumps 333-fold, so
charge builds up on the coastline. That charge drives a galvanic (TM) current,
and $\mathbf E=\nabla\times(F\hat{\mathbf z})$ cannot represent it. Each
wavenumber $k_y$ now needs both field components along strike, $E_y$ and
$H_y$: the standard coupled 2.5-D form of controlled-source EM (Stoyer &
Greenfield 1976; Unsworth et al. 1993; Mitsuhata 2000; Key & Ovall 2011).
With $\gamma^2=k_y^2+i\omega\mu_0\sigma$, the other components follow from
these two,

```math
E_x=-\frac{i\omega\mu_0\,\partial_zH_y+ik_y\,\partial_xE_y}{\gamma^2},\qquad
E_z=\frac{i\omega\mu_0\,\partial_xH_y-ik_y\,\partial_zE_y}{\gamma^2},
```

and the $y$ components of Ampère's and Faraday's laws become

```math
\nabla\cdot\Big(\frac{\sigma}{\gamma^2}\nabla E_y\Big)-\sigma E_y
+ik_y\Big[\partial_x\Big(\frac{\partial_zH_y}{\gamma^2}\Big)-\partial_z\Big(\frac{\partial_xH_y}{\gamma^2}\Big)\Big]=0,
```

```math
\nabla\cdot\Big(\frac{i\omega\mu_0}{\gamma^2}\nabla H_y\Big)-i\omega\mu_0H_y
+ik_y\Big[\partial_z\Big(\frac{\partial_xE_y}{\gamma^2}\Big)-\partial_x\Big(\frac{\partial_zE_y}{\gamma^2}\Big)\Big]
=-\partial_z\Big(\frac{i\omega\mu_0}{\gamma^2}\,ik_y\hat\psi\,\delta(z+h)\Big).
```

The source is the equivalent sheet of §5.7, whose northward part
$ik_y\hat\psi$ drives $H_y$. In the $E_y$ equation its term is multiplied by
$\sigma$, which is zero in the air. The coupling terms vanish inside any
uniform region. They act only where $\gamma$ jumps: at the surface, at the
layer interfaces and at the coast.

**Numerics.**

- *Elements.* Q1 elements on the meshes of §5.1, with $\sigma$ constant in
  each element. The system is complex symmetric. On a rectangle the coupling
  integral does not depend on the element's size.
- *Air.* The air is an exact insulator. There $\mathbf H=-\nabla\Phi$ does not
  depend on $E_y$, so $E_y$ unknowns live only in the earth and $H_y$
  unknowns everywhere. This is the exact $\sigma_{\rm air}\to0$ limit; no
  small air conductivity has to be chosen.
- *Source.* The sheet makes $H_y$ jump by $-ik_y\hat\psi$ across $z=-h$,
  which a continuous field cannot do. The load uses the mean of
  $\partial_z w$ from the elements above and below. That smears the sheet
  over two element rows centred on $z=-h$, which changes the field in the
  earth only by $O((k\,\Delta z)^2)$.
- *Solver.* The unscaled blocks span about ten orders of magnitude, and
  SuperLU's partial pivoting then more than quintupled the fill. Scaled to a unit
  diagonal, the system factors with diagonal pivots in 0.2–0.3 s
  (58 000 unknowns, residual ≤ $1.2\times10^{-15}$).
- *Cost.* At $k_y=0$ the source excites only $E_y$ (2-D Fukushima, §5.6), so
  that term is the E-polarization solve of §5.1. With the 209 wavenumbers of
  §5.7, one coast position takes about 1 min.

Code: `src/induction_fem/fem25d_coupled.py`; tests:
`tests/test_fem25d_coupled.py`; figures and numbers:
`scripts/make_fem_coast_figures.py` (about 5 min).

**Validation.**

| Check | Result |
|---|---|
| Layered earth: depth-integrated current maps vs the exact solution of §3 ($\lvert x\rvert\le1000$, $\lvert y\rvert\le1500$ km) | $K_{\rm north}$ 0.11 % (Re) and 0.35 % (Im), $K_{\rm east}$ 0.19 % and 0.22 % of the peak |
| Layered earth: current crossing the midplane within $\lvert x\rvert<X$, $X\le5000$ km | within $8\times10^{-4}\,I_0$ of the exact value* |
| Coast, $k_y\to0$: $E_y$ at $k_y=10^{-9}$ m⁻¹ vs the 2-D coast of §5.4 | $1.2\times10^{-3}$; $4.6\times10^{-4}$ after one bisection |
| Coast: normal current $\sigma E_x$ on either side of the coastline (middle ocean row) | equal to 0.8 %; 0.07 % after two bisections |
| Coast: $J_z$ in the top element row (zero at the surface) | 0.2–0.4 % of $\lvert\mathbf J_h\rvert$ |
| Along-track period doubled ($P\to2P$) | return lobe and its ocean share change by ≤ $6\times10^{-4}\,I_0$; current crossing the coast by < $10^{-4}\,I_0$ |
| Mesh bisected once (58 000 → 233 000 unknowns) | return lobe, its ocean share and the current crossing the coast change by ≤ $5\times10^{-4}\,I_0$ |

\* Once the exact reference's $k=0$ cell is $I_0L$, as for the FEM
(§5.7). With the $I_0L/2$ of §3, the difference grows as
$X\,I_0L/P^2$ (0.0075 $I_0$ at 3000 km).

The layered check tests the coupling terms themselves. Over a layered earth
$E_y$ and $H_y$ are both non-zero and couple at the surface and at every
interface. The coast checks test conservation of charge: the normal current
stays continuous although $E_x$ jumps 333-fold. The rows that touch the two
corners of the ocean (the shoreline and the foot of the vertical wall)
converge more slowly: the field is singular there, like $B_z$ in §5.4.

![Depth-integrated current over a coast](figures/fem_coast25d_maps.png)

**Figure 5.9.** Depth-integrated earth current, Re $\mathbf K$, under the
1000 km electrojet (orange, flowing east as the arrowhead shows; ⊗ and ⊙
mark the field-aligned currents flowing down and up),
$T$ = 300 s, coupled 2.5-D FEM. (a) No coast (PV98). (b–d) Ocean
(0.3 Ω m, 4 km) south of the white line, with the electrojet (b) 300 km
offshore, (c) over the coast and (d) 300 km inland. The colour scale is
shared and clipped at 2.5 A m⁻¹. Arrows show direction only.

**Results.** "Return lobe" $R^-$ is the westward (negative) part of
Re $K_{\rm east}$ integrated across the midplane $y=0$, divided by $I_0$.
All budgets stop at $\lvert x\rvert$ = 1000 km. The model is a row of
electrojets a period $P$ apart, whose net current through the midplane is
$-I_0L/P$ (−0.049 $I_0$) instead of zero. Nearly all of that sits in the
far forward current, so within 1000 km the period changes the budgets by less
than 0.002 $I_0$.

| Electrojet | Return lobe $R^-$ ($I_0$) | Ocean's share of $R^-$ | Same strip, no coast | Infinite electrojet: ocean's share (§5.4) | Current crossing the coast, $y>0$ ($I_0$) | Peak $\lvert$Re $\mathbf K\rvert$ (A m⁻¹) |
|---|---|---|---|---|---|---|
| no coast | −0.379 | – | – | – | – | 1.19 |
| 300 km offshore | −0.462 | **0.98** | 0.05 | 0.89 | −0.209 − 0.019i | 2.29 |
| over the coast | −0.430 | **0.72** | 0.03 | 0.63 | −0.093 + 0.009i | 6.7 (edge strip; depends on the mesh) |
| 300 km inland | −0.394 | **0.03** | 0.001 | 0.19 | +0.194 + 0.035i | 1.20 |

- **Under the electrojet, the ocean takes more of the return than for an
  infinite electrojet.** With the electrojet over the sea it carries 98 %
  of the return lobe, and the lobe itself grows from −0.38 to −0.46 $I_0$.
  The return also narrows: the peak $K$ almost doubles (Figure 5.10a).
  Over the coastline the ocean carries 72 %. A tenth of that flows in the
  edge strip of §5.4, within 5 km (one ocean skin depth) of the shore, and
  half within 50 km (Figure 5.10b).
- **A coast 300 km away barely sees the return.** With the electrojet
  inland, the ocean carries 3 % of the return lobe, against 19 % for an
  infinite electrojet. The finite electrojet's return is confined to about
  ±340 km, whereas the infinite electrojet's $1/x^2$ tail reaches the ocean.
  Beyond the lobe the earth current flows east, with the electrojet,
  closing the system. The ocean prefers that current too: it carries
  52–58 % of the eastward current within 1000 km in all three cases.
- **Current crosses the coastline.** For an infinite electrojet nothing
  crosses. Here 0.09–0.21 $I_0$ crosses on each side of the midplane,
  peaking just beyond the electrojet's ends ($y\approx\pm520$ km;
  Figure 5.10d). The current enters the ocean at one end of the electrojet
  and leaves at the other, so the ocean's along-shore current closes through
  the land. This is the galvanic part that only the coupled form contains.
- **Ignoring the coupling.** Solving the scalar equation of §5.7 with
  $\sigma(x,z)$ (inductive only) gets the midplane budget roughly right: an
  ocean share of 0.75 against 0.72, with the electrojet over the coast. It
  gets the coast itself wrong. It drives current across the coastline in the
  ocean that cannot continue on land, and its map differs from the coupled
  one by up to 2.5 times the peak. Anything at or near the coast needs the
  coupled form.

![Return current across the midplane and across the coast](figures/fem_coast25d_profiles.png)

**Figure 5.10.** (a–c) Re $K_{\rm east}$ across the midplane of the
1000 km electrojet ($y$ = 0), $T$ = 300 s, with the coast (black) and without
it (dashed); the ocean's part is shaded. The dotted line marks the
coastline. The spikes at the coast are the ocean-edge strip of §5.4. They are
clipped, and their height depends on the mesh. (d) Re $K_{\rm north}$
crossing the coastline (positive onto land), along the coast. It is odd in
$y$, so only the east half is shown; the grey line marks the electrojet's
east end.

**Limits.** The ocean has a vertical wall and extends to $x\to-\infty$. Only
real parts and one period are shown. The coast is straight and parallel to
the electrojet. A coast at an angle to it, or a curved one, needs 3-D.

## 5.9 The electric field at the sea floor and below it

A submarine cable lies on the sea floor and is driven by the horizontal
electric field there; a land network sees the field at the ground surface.
This section maps that field, at the top of the solid earth, for the cases of
§5.8: the sea floor (4 km deep) under the ocean, the ground surface on land.
It compares the finite electrojet with the infinite one of §5.4 and shows
vertical sections through the coast. Fields are for $I_0$ = 1 MA and scale
with it; $T$ = 300 s.

**Numerics.**

- *Field along the coast.* $E_{\rm east}$ is an unknown of the coupled form,
  so it is read at the sea-floor nodes.
- *Field across the coast.* $E_{\rm north}$ follows from $\partial_zH_y$
  (§5.8). An element gives that derivative to second order only at its
  centre, so it is extrapolated to the sea floor from the two element rows
  below it. Taken from one row, $E_{\rm north}$ at the land surface is 3–4 %
  of its peak out; from two, 0.1 %. The rows above, in the ocean, are too few
  per skin depth to help.
- *The ocean's resolution.* The 4 km ocean is 0.8 skin depths
  ($\delta$ = 4.8 km at 300 s). With the three element rows of §5.8, Im
  $E_{\rm east}$ at the sea floor is 1.4 % of the peak out. These runs use
  twice the elements per skin depth: six ocean rows, 65 000 unknowns and
  about 70 s per case.
- *Sections.* The Fourier sums for $\mathbf E$ at chosen positions along the
  electrojet are accumulated during the wavenumber loop.

Code: `seafloor_field`, `section` and `line_seafloor` in
`src/induction_fem/fem25d_coupled.py`; figures and numbers:
`scripts/make_fem_seafloor_figures.py` (about 5 min).

**Validation.**

| Check | Result |
|---|---|
| Land surface of PV98 (no ocean) vs the exact solution of §3 | ≤ 0.15 % of the peak $\lvert\mathbf E_h\rvert$ |
| Sea floor under a uniform 4 km ocean on PV98 vs the exact solution at 4 km | ≤ 0.35 % of the peak (1.4 % with three ocean rows) |
| Sections: $\int\sigma\mathbf E\,dz$ vs the current maps of §5.8 | equal to $10^{-15}$ |
| Coast: elements per skin depth doubled again (75 000 unknowns) | maps change by ≤ 0.2 % of the peak beyond 20 km of the coast; profiles by ≤ 1.5 %, except $E_{\rm north}$ on the sea floor within 5 km of the coast wall (≤ 0.01 V/km) |

The one value that does not converge is the sea floor at the foot of the
vertical coast wall. That corner is singular, like the shoreline in §5.4. In
the element next to it, $E_{\rm north}$ changes from 0.85 to 0.71 V/km when
the mesh is refined, against ≤ 0.03 V/km on the rest of the sea floor. Values
quoted below are therefore taken at fixed distances from the coast.

![Electric field at the sea floor and the ground surface](figures/fem_seafloor25d_maps.png)

**Figure 5.11.** Horizontal electric field at the top of the solid earth (the
sea floor under the ocean, the ground surface on land) under the 1000 km
electrojet (orange, flowing east), $I_0$ = 1 MA, $T$ = 300 s, coupled 2.5-D FEM. Colour:
the largest field over a cycle (the semi-major axis of its polarization
ellipse), on a log scale. Lines: its direction. (a) No coast (PV98). (b–d)
Ocean (0.3 Ω m, 4 km) south of the white line, with the electrojet
(b) 300 km offshore, (c) over the coast and (d) 300 km inland.

![Sea-floor electric field across the coast](figures/fem_seafloor25d_profiles.png)

**Figure 5.12.** The field of Figure 5.11 across the coast (shaded: ocean).
(a–c) $\lvert E_{\rm east}\rvert$ on the electrojet's midplane ($y$ = 0) for
the finite electrojet (black), the infinite electrojet of §5.4 with the same
current (blue, 2-D FEM), and the finite electrojet without the coast (grey).
(d–f) $\lvert E_{\rm north}\rvert$, the field across the coast, at the
electrojet's east end ($y$ = 500 km). An infinite electrojet parallel to the
coast has none.

![Vertical sections through the coast](figures/fem_seafloor25d_sections.png)

**Figure 5.13.** North–depth sections through the coast; rows: the
electrojet 300 km offshore, over the coast and 300 km inland. (a, d, g)
Re $J_{\rm east}$ on the midplane, where the return current flows. (b, e, h)
Re $J_{\rm north}$ at the east end, where current crosses the coast. (c, f, i)
Re $E_{\rm north}$ there. Colour scales are symmetric-logarithmic; depth is
on a square-root scale. Black lines: the ocean; dashed: the PV98 interfaces
at 20 and 50 km. ⊙: the electrojet's position (110 km up), its current
flowing toward the reader.

**Results.**

| Electrojet | Sea floor, $\lvert E_{\rm east}\rvert$ max on the midplane (V/km) | Same, infinite electrojet | Land, same | Same, infinite electrojet | Land at the end, $\lvert E_{\rm north}\rvert$ 2 / 10 / 50 km from the coast (V/km) | Same, no coast |
|---|---|---|---|---|---|---|
| no coast | – | – | 2.56 | 3.54 | – | – |
| 300 km offshore | **0.16** | 0.20 | 0.27 | 0.26 | **1.12** / 0.78 / 0.56 | 0.44 / 0.43 / 0.40 |
| over the coast | **0.50** | 0.67 | 1.44 | 2.07 | **0.59** / 0.43 / 0.42 | 0.01 / 0.05 / 0.24 |
| 300 km inland | **0.08** | 0.19 | 2.58 | 3.52 | **1.24** / 0.87 / 0.66 | 0.44 / 0.44 / 0.47 |

Sea-floor maxima exclude the 2 km next to the coast (see above).

- **The ocean screens the sea floor.** With the electrojet 300 km offshore,
  the sea floor beneath it sees 0.16 V/km, 16 times less than the ground
  under the same electrojet without the ocean (2.56 V/km). That is the value
  for a uniform 4 km ocean (0.163 V/km). Land 300 km from the electrojet sees
  more (0.27 V/km) than the sea floor directly beneath it.
- **The infinite electrojet overestimates.** On the sea floor its field
  along the coast is 1.3 times the finite electrojet's with the electrojet
  offshore or over the coast, and 2.3 times with it 300 km inland (0.19
  against 0.08 V/km). There the finite electrojet's return current stays
  on land (§5.8). On land it is 1.0–1.4 times larger.
- **The coast amplifies the field across it, on land.** Near the
  electrojet's ends current crosses the coastline (§5.8). In the ocean it
  needs little field: $E_{\rm north}$ on the sea floor is at most
  0.03 V/km. On entering resistive land it needs much more. Within 2 km of
  the shore, $E_{\rm north}$ is 2.6–2.8 times its value without the coast
  (electrojet offshore or inland), 1.8–2.0 times at 10 km and 1.4 times at
  50 km. With the electrojet over the coast, its end sits on the coastline,
  where $E_{\rm north}$ would otherwise vanish; the coast makes nearly all of
  the 0.59 V/km there. An infinite electrojet parallel to the coast has no field
  across it, so a 2-D model misses this entirely.
- **In depth** (Figure 5.13), the return current flows in the ocean, in the
  crust below it and in the 50 Ω m half-space; the resistive layer at
  20–50 km carries little. At the electrojet's end, $J_{\rm north}$ passes
  continuously through the coast wall while $E_{\rm north}$ jumps by the
  333-fold contrast: the charge on the coastline at work.

**Limits.** As for §5.8: a vertical coast wall, a flat sea floor, one period
and one electrojet length. The field near the wall's foot is singular. A
cable's voltage is the integral of the field along its route, which these
maps provide but which is not computed here.

## 5.10 Recommended next steps

1. **Decide together** whether the coast results belong in the paper. They
   are the cleanest new statements FEM offers. For an infinite electrojet the
   return is complete and the ocean captures it preferentially, with an edge
   strip at the coast (§5.4). For a finite one the ocean captures even more
   of the return beneath the electrojet, but little of it from 300 km away,
   and current crosses the coast near the ends (§5.8).
2. **Realistic coast:** a continental-shelf profile, sediments, and a
   comparison of the ocean-edge current with the transmission-line
   adjustment distance of Boteler et al. (2023). *The shelf, and the
   adjustment distance for its columns, are now in [§7](07_shelf_and_cim.md);
   sediments are not yet modelled.*
3. **Cable voltages.** Integrate the sea-floor and land fields of §5.9 along
   real cable routes, including the landing at the coast, where the field
   across the coast peaks on land.
4. **Other periods and lengths** (60 and 3600 s; $L$ = 500–2000 km), and
   imaginary parts, for the coast cases.
5. **Replace the Dirichlet box** by a dipole Robin condition, so the total
   is $-I$ without extrapolation.
6. **3-D only if needed** (finite electrojet over a curved coast, or one at
   an angle to it), using an existing Nédélec or finite-volume code validated
   against the spectral solution of §3 and the 2.5-D FEM.

*References:* Boteler & Pirjola (1998), *GJI* 132, 31–40; Boteler et al.
(2023), *IJG* 14, 767–791; Fukushima (1976), *Rep. Ionos. Space Res. Japan*
30, 35–40; Key & Ovall (2011), *GJI* 186, 137–154; Mitsuhata (2000),
*Geophysics* 65, 465–475; Pirjola & Viljanen (1998, PV98), *Ann. Geophys.*
16, 1434–1444; Stoyer & Greenfield (1976), *Geophysics* 41, 519–530;
Thomson & Weaver (1975), *JGR* 80, 123–129; Unsworth, Travis & Chave (1993),
*Geophysics* 58, 198–214; Weidelt (1972), *Z. Geophys.* 38, 257–289
(C-response).
