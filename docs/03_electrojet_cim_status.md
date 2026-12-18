# 3. Electrojet + field-aligned currents: CIM and exact solution

[← 2. Results](02_plane_wave_results.md) · [Contents](README.md) · [4. Literature →](04_literature.md)

## 3.1 Goal

Stage 2 of the paper replaces the plane wave with a finite auroral electrojet:
a horizontal line current of length $L$ at height $h$, closed by field-aligned
currents (FACs) at its ends, the "U-shaped" system of Pirjola & Viljanen
(1998). The new figure we want is the **induced current pattern in the earth
at a fixed depth**. We expect large horizontal loops beneath and beyond the
electrojet, a spatial mirror of the ionospheric current, rather than a
vertical return.

**The field-aligned currents are in every model here.** They are not dropped.
By Fukushima's theorem (§3.2) the FACs and the line current give the same
fields below the ionosphere as an equivalent horizontal system: the line plus
radial currents converging into its west end and diverging from its east end.
Every solver in this note (CIM, exact, FEM) uses that equivalent source, and
§3.4 checks that the CIM and the exact solution agree on it. The equivalent
current closes horizontally in the ionosphere, on circular arcs through the
two ends (§6.0).

## 3.2 Method

**Fukushima (1976).** Take a uniform-conductance ionosphere fed by straight,
vertical, semi-infinite field-aligned currents, with total inflow equal to
outflow. The vertical currents together with the Pedersen currents they drive
produce **no magnetic field below the ionosphere**. The proof is Ampère's law
on circles about each line current, $2\pi r H_\phi = i(z)$, which is the
cylindrical analogue of our $H(z)$ = current below $z$. The result is
magnetostatic and says nothing about $E$. Hall currents and curved field lines
need corrections (Fukushima's system B1). Archer et al. (2026) state the
conditions precisely, and find that the cancellation holds to within about
1 nT even with finite field-aligned currents.

**Pirjola & Viljanen (1998) extend it to induction.** A semi-infinite vertical
current plus its radial horizontal spreading gives zero total surface $B$ and
zero total surface **horizontal** $E$ over a layered earth, up to terms of
order $(k_0/k)^2$ (displacement currents). The equivalence holds for the
total horizontal $E$ only, not the primary and induced parts separately, and
not for vertical $E$. The U-current is therefore equivalent to a purely
horizontal system: the line current plus radial currents converging and
diverging at its ends. Thomson & Weaver's CIM then applies, with the image of
a source at height $h$ placed at depth $h + 2p$:

```math
p = \frac{Z}{i\omega\mu_0}\quad\text{(PV98 eq. 1)}, \qquad
p_{\text{vertical}} = \frac{Z}{i\omega\mu_0}\,\frac{1}{1 - b^2/k_0^2}\quad\text{(eq. 2)} .
```

Using the horizontal-equivalent system avoids eq. (2) and the image charges a
direct image of the vertical currents would need. The PV98 electrojet
has semi-infinite vertical FACs; only its horizontal segment is finite. It
therefore meets Fukushima's conditions, unlike the finite field-aligned
structures studied by Archer et al.

**Validation target (PV98).** $L$ = 1000 km, $h$ = 110 km, $I$ = 1 MA,
$T$ = 300 s. The earth has three layers: 20 km of 100 Ω m, 30 km of
2000 Ω m, then a 50 Ω m half-space. This gives $p = 57 - 42i$ km; our layered
impedance gives $56.8 - 42.1i$ km. PV98 compare CIM with exact Häkkinen & Pirjola (1986)
integrals along profiles at $y$ = 100 km and 500 km (the electrojet end, where
$B_y$ and $E_x$ become significant) and find excellent agreement.

## 3.3 Implementation

Both routes use PV98's coordinates: $x$ north, $y$ east, $z$ down, earth surface $z = 0$. The electrojet carries $I_0$ along $+y$ from $A=(0,-L/2)$ to $B=(0,L/2)$ at $z=-h$. A field-aligned current flows down into $A$ and up out of $B$. By Fukushima and PV98's appendix, below the ionosphere this is equivalent to a horizontal system at $z=-h$: the line $A\to B$, plus a radial current converging uniformly into $A$ and one diverging from $B$ (PV98 Fig. 2).

**CIM** (`electrojet_cim/cim.py`). The earth is replaced by the mirror image of the equivalent system, with reversed currents, at depth $z = h + 2p$. Surface fields come from the vector potential $\mathbf A$ of the real and image currents, through $\mathbf B = \nabla\times\mathbf A$ and $\mathbf E = -i\omega\mathbf A$ (PV98 eq. A12). Every term is a closed form that stays analytic in the complex image distance:

- **Line segment** (lateral offset $x$, vertical distance $d$, $s^2 = x^2 + d^2$):
  - $A_y = \tfrac{\mu_0 I}{4\pi}\left[\sinh^{-1}\tfrac{y_2-y}{s} - \sinh^{-1}\tfrac{y_1-y}{s}\right]$
  - Biot–Savart field: $\mathbf B = \tfrac{\mu_0 I}{4\pi s^2}\left[\tfrac{y_2-y}{R_2}-\tfrac{y_1-y}{R_1}\right]\,(d,\ 0,\ -x)$
- **Radial sheet** carrying $I$ outward from a point (PV98 eq. A22), with $R=\sqrt{\rho^2+d^2}$:
  - $A_\rho = \tfrac{\mu_0 I}{4\pi}\,\tfrac{\rho}{R+d}$
  - $B_\phi = -\tfrac{\mu_0 I}{4\pi}\,\tfrac{\rho}{R(R+d)}$. This is minus the field of a semi-infinite vertical current, i.e. Fukushima's theorem.
  - $B_z = 0$.

The CIM gives surface fields only.

**The same fields in closed form.** Viljanen, Pirjola & Amm (1999, *Earth
Planets Space* 51, 933–945, Appendix, eqs. A.1–A.3) write these surface fields
directly, without $\mathbf A$:

- (A.2): $B_x$, $B_z$ and $E_y$ of the line;
- (A.3): $B_x$, $B_y$, $E_x$ and $E_y$ of the radial current that stands in for
  a downward FAC; the upward FAC follows by moving it to the other end and
  changing every sign;
- each image follows from $h \to h + 2p$, with the signs of $E$ and of the
  line's $B_z$ reversed.

Our code equals these formulas, term by term, to $10^{-12}$ of the peak. Two
printed signs are wrong: $B_z$ in (A.2b) and $B_y$ in (A.3b) must be reversed.
Biot–Savart for the line and for a vertical current, from independent code,
shows which. With those two signs reversed, this is the more convenient form
for the paper.

**Exact reference** (`electrojet_cim/spectral.py`; no shared code). A divergence-free horizontal sheet current excites only the TE mode of a layered earth. With the 2-D Fourier transform over $(x,y)$ and $k=|\mathbf k|$:

```math
\hat{\mathbf E}(\mathbf k,0) = -i\omega\mu_0\,\hat{\mathbf J}_s(\mathbf k)\,e^{-kh}\,\frac{C(k)}{1+kC(k)},\qquad
\hat{\mathbf B}_h(\mathbf k,0) = \mu_0\,e^{-kh}\,\frac{(\hat J_{s,y},\,-\hat J_{s,x})}{1+kC(k)},\qquad
\hat B_z = -\frac{k_x\hat E_y - k_y\hat E_x}{\omega}.
```

$C(k)$ is the inductive scale length (C-response) of the layered earth. It comes from the standard recursion with $\Gamma_j=\sqrt{k^2+i\omega\mu_0\sigma_j}$, and $C(0) = Z/(i\omega\mu_0) = p$. Inside the earth, $\hat{\mathbf E}(\mathbf k,z) = \hat{\mathbf E}(\mathbf k,0)\,t(k,z)$, where $t$ is the 1-D TE transfer function, and the current density is $\mathbf J = \sigma(z)\,\mathbf E$. It is horizontal, because the TE mode has no vertical current. The equivalent system's spectrum is analytic, and $\mathbf k\cdot\hat{\mathbf J}_s=0$:

```math
\hat J_{s,x} = -2I_0\sin(k_yL/2)\,\frac{k_x}{k^2},\qquad \hat J_{s,y} = 2I_0\sin(k_yL/2)\,\frac{k_x^2}{k_y k^2}.
```

It is sampled on a 1024 × 1024 grid with 20 km spacing (20 480 km period) and inverted by FFT. Profiles at arbitrary points use exact trigonometric interpolation. One solution takes about 0.3 s.

**The CIM as an approximation.** The complex image is exactly what this formula gives when $C(k)$ is replaced by $\tanh(kp)/k$. That kernel equals $p$ at $k=0$, and its reflection coefficient is $-e^{-2kp}$. The CIM error is therefore the difference between $\tanh(kp)/k$ and the true $C(k)$ over the wavenumbers $k \lesssim 1/h$ that the source excites.

## 3.4 Validation (`tests/test_equivalence.py`, 31 tests)

| Check | Result |
|---|---|
| Fukushima's theorem in free space: true U-current (vertical legs, finite-wire Biot–Savart) vs. horizontal equivalent (closed forms), 300 random points below the ionosphere | agree to $10^{-8}$ (legs cut at $10^6$ km) |
| Fourier source spectrum vs. the closed forms (insulating earth) | $<10^{-4}$ (aliasing about $4\times10^{-5}$) |
| Real-space CIM vs. the Fourier solution with the image kernel $\tanh(kp)/k$ | $<10^{-4}$ (about $10^{-5}$): the complex image is implemented correctly |
| $C(0)$ vs. plane-wave $p$; depth transfer at $k=0$ vs. the stage-1 two-layer $E(z)$; $\int\sigma t\,dz = 1/Z$ (Ampère) | to $10^{-10}$ |
| PV98 image depth | $p = 56.8 - 42.1i$ km (PV98: $57-42i$ km) |
| **CIM vs. exact**, PV98 case, profiles at $y$ = 100 and 500 km | largest deviation 1.3 % of the peak ($B$), 1.6 % ($E$) |
| Closed forms of Viljanen et al. (1999, Appendix), electrojet off the origin, PV98 and Québec earths | equal to $10^{-12}$ once the two misprinted signs are reversed. As printed, $B_z$ and $B_y$ come out reversed; Biot–Savart confirms the correction |
| Broken images (Re $p$ only; $p=0$; image at $h+p$) | all fail, with deviations above 6 %, so the comparison is not vacuous |
| Long electrojet: $L$ = 10 000 → 40 000 km vs. the infinite-line CIM | deviation falls as $1/L$ (0.8 % at 40 000 km). The end currents have long-range $1/\rho$ fields |
| Earth current at 10 km depth | horizontal; finite-difference divergence < 2 % of its parts |

![PV98 profiles at y = 100 km](figures/ej_pv1998_profiles_y100km.png)

**Figure 3.1.** Surface $B_x, B_y, B_z, E_x, E_y$ (real parts top, imaginary parts bottom) along $x$ at $y$ = 100 km, for PV98's case: $L$ = 1000 km, $h$ = 110 km, $I_0$ = 1 MA, $T$ = 300 s; three-layer earth. Solid: exact layered-earth solution. Dashed: CIM. Compare PV98 Fig. 3. The same plot at the end of the electrojet ($y$ = 500 km, where $B_y$ and $E_x$ become large) is [`figures/ej_pv1998_profiles_y500km.png`](figures/ej_pv1998_profiles_y500km.png).

**How good is the CIM?** The table gives the largest deviation along the two profiles, as a % of the peak, for $B$ / $E$. `scripts/cim_accuracy_table.py` prints it.

| Earth | 60 s | 300 s | 3600 s |
|---|---|---|---|
| PV98 three-layer | 1.3 / 2.3 | 1.3 / 1.6 | 1.8 / 2.1 |
| Uniform 100 Ω m | 0.6 / 1.1 | 1.7 / 2.3 | 3.1 / 3.8 |
| Uniform 1000 Ω m | 2.3 / 2.9 | 3.1 / 3.7 | 1.8 / 3.1 |
| Québec five-layer (Boteler & Pirjola 1998) | 2.7 / 3.5 | 1.8 / 2.0 | 0.7 / 0.9 |
| Case B (3000 over 10 Ω m) | 0.6 / 0.7 | 0.1 / 0.2 | 0.2 / 0.3 |
| **Case A (10 Ω m, 10 km over 3000 Ω m)** | 0.6 / 3.7 | **7.4 / 15** | **15 / 19** |

The CIM holds to a few percent except for a thin conductor over a resistor at long periods. That includes the Québec earth, whose 15 km crust of 20 000 Ω m lies over a 3 Ω m base at 350 km depth. There $C(k)$ varies strongly over $k\lesssim 1/h$: the resistive substratum's $\Gamma \approx k$ once $k$ exceeds its $\sqrt{\omega\mu_0\sigma}$. This is a known limitation of the plane-wave image depth, and it matters for coastal and sedimentary settings.

## 3.5 Result: where the electrojet's return current flows

![Earth current at 10 km depth](figures/ej_ground_current_pattern.png)

**Figure 3.2.** Induced current density at 10 km depth (top layer, 100 Ω m) under the PV98 U-current: (a) Re $\mathbf J$, (b) Im $\mathbf J$. Colour shows magnitude and arrows show direction. The red line is the electrojet; its arrowhead gives the current's direction (east). The circled cross and circled dot mark where the field-aligned current flows down into its west end and up out of its east end. All are projected onto the ground. Exact solution, $T$ = 300 s.

Under the eastward electrojet the earth current flows **west**. It continues past both ends, then turns north and south and comes back east at distances of 700–1000 km. It forms two large horizontal loops, one either side of the electrojet. This is the picture proposed for the paper: a horizontal mirror of the ionospheric U-current, with no vertical return.

![Return current under the midpoint](figures/ej_return_current_profile.png)

**Figure 3.3.** (a) Depth-integrated earth current $K_y$ across the electrojet's midpoint ($y=0$), $T$ = 300 s. (b) Earth current crossing the vertical plane $y=0$ within $|x|<X$, divided by $I_0$ (real part), for $T$ = 60, 300 and 3600 s. Grey dashed: the CIM image sheet, $-1 + (2/\pi)\arctan(2X/L)$.

How much of the electrojet current returns beneath it? Take the real part of the earth current through $|x|<X$ at its most negative:

| Earth | 60 s | 300 s | 3600 s |
|---|---|---|---|
| PV98 three-layer | −0.43 at 280 km | −0.38 at 340 km | −0.27 at 560 km |
| Uniform 1 Ω m (near perfect conductor) | −0.47 at 260 km | −0.46 at 260 km | −0.44 at 280 km |
| Case A | −0.47 at 260 km | −0.45 at 320 km | −0.15 at 1260 km |
| Case B | −0.33 at 380 km | −0.32 at 380 km | −0.29 at 440 km |

So **at most about 45 % of $I_0$ flows back under a 1000 km electrojet**. It is spread over a few hundred km, because the earth current spreads laterally over about $h$. The rest closes through the end loops. Beyond about 2000 km the curve follows the image sheet, and the net current through the whole plane tends to zero. The image itself is a fictitious current concentrated at depth $h+2p$. It reproduces the surface fields, but not the distribution of the real earth current (grey curve).

The 2.5-D finite-element model of [§5.7](05_fem_feasibility.md#57-the-finite-electrojet-by-25-d-fem) reproduces Figure 3.2 to 0.35 % of the peak (Figure 5.5). It also compares the finite electrojet with an infinite one (Figure 5.8).

## 3.6 Not yet done

- **Comparison with Boteler & Pirjola (1998, GJI 132, 31-40).** The infinite-line limit is tested against our own image formulas (the $L\to\infty$ limit of the finite code). A comparison with their published numbers needs the paper. **We still need a copy.**
- **Fukushima's assumptions.** Vertical field lines and a uniform-conductance ionosphere are built in, through the equivalent source. Hall currents and inclined field lines (Fukushima's B1 correction) are not modelled.
- **Earth structure.** Only layered (1-D) earths are handled, and displacement currents are neglected, as in PV98. Laterally varying earths, such as a coast, need numerical modelling. See [§5](05_fem_feasibility.md).
- The circular-source figures in `plotting.py` (a ring and a distributed azimuthal sheet) now use the exact solver. They are illustrations only and are not reproduced here.

[§1.6](01_plane_wave_theory.md#16-result-3-the-currents-centroid-is-the-cim-image-depth)
already links the two stages: for any layered earth, the plane-wave induced
current's centroid depth is exactly the CIM image depth $p$.
