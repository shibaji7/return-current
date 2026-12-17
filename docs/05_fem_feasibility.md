# 5. Finite-element modelling: a feasibility study

[← 4. Literature](04_literature.md) · [Contents](README.md)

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

Code: `src/induction_fem/` (`fem1d.py`, `fem2d.py`, `fem25d.py`, and
`reference.py`, the independent analytic references). Tests:
`tests/test_fem1d.py`, `tests/test_fem2d.py`, `tests/test_fem25d.py`
(50 tests, about 10 s). Scripts: `scripts/fem_feasibility.py` (about 1 min;
tables in `outputs/fem/fem_summary.md`) and
`scripts/make_fem_electrojet_figures.py` (§5.7, about 25 s).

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
  about 200 solves, 14 s). Over a coast it also needs the TM mode.
- **Not yet done.** The comparison with Boteler & Pirjola (1998)'s
  published numbers is still missing; as in §3.6, we need the paper. Our
  CIM reference is their formula as we understand it. B-polarization (TM: a
  current across the coast, with charges on the boundary) is not
  implemented.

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
TE–TM form (§5.7). A 3-D solver is needed only for a finite electrojet over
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
of Figures 3.2 and 5.5. The dashed line marks Re $p$ = 57 km. The mesh is
bisected twice for smooth shading.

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
standard coupled 2.5-D formulation. That is the natural route to a finite
electrojet over a straight coast, still at 2-D cost per wavenumber. A curved
coastline needs 3-D.

## 5.8 Recommended next steps

1. **Decide together** whether the coast result belongs in the paper. It is
   the cleanest new statement FEM offers: complete return, captured
   preferentially by the ocean, with an edge-current strip at the coast.
2. **Realistic coast:** a continental-shelf profile, sediments, and a
   comparison of the ocean-edge current with the transmission-line
   adjustment distance of Boteler et al. (2023).
3. **Add the TM mode** in the same code (unknown $H_x$, weight $\rho$). This
   covers currents across the coast and the classic coast effect on $E_y$.
4. **Coupled 2.5-D** (unknowns $E_y$, $H_y$ per wavenumber; §5.7). This
   gives a *finite* electrojet over a straight coast, which shows how much
   of its return current the ocean captures, still at 2-D cost.
5. **Replace the Dirichlet box** by a dipole Robin condition, so the total
   is $-I$ without extrapolation.
6. **3-D only if needed** (finite electrojet over a curved coast), using an
   existing Nédélec or finite-volume code validated against the spectral
   solution of §3 and the 2.5-D FEM.

*References:* Boteler & Pirjola (1998), *GJI* 132, 31–40; Boteler et al.
(2023), *IJG* 14, 767–791; Fukushima (1976), *Rep. Ionos. Space Res. Japan*
30, 35–40; Pirjola & Viljanen (1998, PV98), *Ann. Geophys.* 16, 1434–1444;
Thomson & Weaver (1975), *JGR* 80, 123–129; Weidelt (1972), *Z. Geophys.* 38,
257–289 (C-response).
