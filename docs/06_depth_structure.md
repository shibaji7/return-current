# 6. How deep does the induced current go?

[← 5. FEM](05_fem_feasibility.md) · [Contents](README.md) · [7. Shelf and the CIM at a coast →](07_shelf_and_cim.md)

The paper's answer to "where is the return current?" has two steps. For a
plane wave (§1) the induced current is horizontal at every depth, and its
depth integral is exactly the surface field $H_0$. No current returns
vertically and nothing flows back at depth. For a finite electrojet (§3, §5)
the earth current closes in horizontal loops near the surface, and the
electrojet's own current returns through the ionosphere. This section shows
the second step in depth, with depth in skin depths. It rests on two exact
results (§6.1) and on the exact layered-earth solution of §3.

Source and period as in §3: the PV98 U-current, $I_0$ = 1 MA, $L$ = 1000 km,
$h$ = 110 km, $T$ = 300 s (60 s and 1 h in the table).

## 6.0 The picture

**The ionospheric current closes in the ionosphere.** By Fukushima's theorem
(§3.2) the field-aligned currents and the electrojet act below the ionosphere
like a horizontal system: the line from the west end A to the east end B, plus
radial currents converging into A and diverging from B. Adding the two radial
systems gives the flow of a source at B and a sink at A. Its stream function is

```math
\psi_{\rm eq}(x, y) = \frac{I_0}{2\pi}\,\arg\frac{\zeta - iL/2}{\zeta + iL/2},
\qquad \zeta = x + iy ,
```

with $\mathbf J = (\partial_y\psi, -\partial_x\psi)$ (north, east). Its
contours are circular arcs through A and B. So the equivalent current runs
east along the electrojet and **back west through the ionosphere**, on arcs
that bulge north and south of it. $\psi_{\rm eq}$ jumps by $I_0$ across the
line, which carries that current.

**The earth current is its mirror.** In each horizontal slice of a layered
earth the induced current is horizontal and divergence-free (for Re
$\mathbf J$ and Im $\mathbf J$ separately). It therefore has a stream function
too, $\hat\psi = -i(k_y\hat J_x - k_x\hat J_y)/k^2$, whose contours are
closed loops. Beneath the electrojet they run west; outside, they come back
east. Drawn at a fixed current step, they are a smoothed, reversed copy of
the ionospheric system.

**How much flows deep.** In a uniform earth each wavenumber decays as
$e^{-\Gamma z}$ (§6.1), so all the current below a depth $z$ is, exactly,

```math
\hat{\mathbf K}_{\rm below}(k, z) = \int_z^\infty \sigma\hat{\mathbf E}(k, z')\,dz'
= \frac{\sigma\hat{\mathbf E}(k, z)}{\Gamma(k)} ,
```

which at $z = 0$ is the depth-integrated current $\mathbf K$. It is
horizontal and divergence-free too, so its stream function, in amperes, can
be drawn at a step in kA and the lines counted. The current crossing any line
between two points is the difference of $\psi$ there.

![Where the return currents are, in 3-D](figures/concept_3d.png)

**Figure 6.1.** The U-current and the current it induces in a uniform
100 Ω m earth at 300 s ($\delta$ = 87 km), at the instant the electrojet
current peaks (real part). Red: the field-aligned currents, down into the west
end and up out of the east end; the electrojet, 1 MA east; and, dashed, its
Fukushima-equivalent return through the ionosphere, 100 kA between arcs. Blue:
on each plane, all the earth current below that depth, depth-integrated,
50 kA between lines. The planes are at the surface, $\delta$ and $2\delta$.
Vertical scale exaggerated 7 times. The outermost lines leave the drawn area
and close outside it.

![The mirror, from above](figures/concept_mirror.png)

**Figure 6.2.** The same system from above, 50 kA between lines in both
panels. (a) The electrojet and its equivalent return in the ionosphere
(⊗: field-aligned current down, at the west end; ⊙: up, at the east end).
(b) The depth-integrated earth current of Figure 6.1 (the top plane). Dashed
red: the electrojet.

The numbers behind the figures ($I_0$ = 1 MA):

- **Ionosphere.** 1 MA flows east along the electrojet and 500 kA returns
  west on each side of it.
- **Earth, all depths.** 396 kA ($0.40\,I_0$) flows west under the
  electrojet, between the loop centres at 320 km north and south of it. It
  comes back east outside them, 198 kA on each side, so no net current
  crosses the midplane (T2, §6.1).
- **Below one skin depth** only 103 kA flows west under the electrojet, a
  quarter of the total.
- **Below two skin depths** 15 kA flows under the electrojet, and it flows
  *east*: the phase-reversed current of §6.1, less than one line of the
  figure.

Code: `cim.equivalent_stream_function`, `spectral.stream_function_hat`,
`SpectralFields.stream_function_on_grid` and `depth.current_below`; tests in
`tests/test_illustrate.py` and `tests/test_depth.py`. Figures:
`scripts/make_concept_figures.py` (`make concept-figures`, a few seconds).

## 6.1 Two exact results

### (T1) A finite source decays faster than it turns

In a uniform earth of skin depth $\delta = \sqrt{2\rho/\omega\mu_0}$, a
horizontal wavenumber $k$ of the source decays with depth as
$e^{-\Gamma z}$, where

```math
\Gamma = \sqrt{k^2 + 2i/\delta^2} = a + ib .
```

Since $\mathrm{Im}\,\Gamma^2 = 2ab = 2/\delta^2$,

```math
ab = \frac{1}{\delta^2}, \qquad a \ge \frac{1}{\delta} \ge b ,
```

with equality only at $k = 0$, the plane wave. ($a^2 - b^2 = k^2 \ge 0$ gives
$a \ge b$, and $ab = 1/\delta^2$ then puts $1/\delta$ between them.) The
phase first turns by $\pi$ at depth $\pi/b$. There the amplitude is

```math
e^{-\pi a/b} = e^{-\pi (a\delta)^2} \;\le\; e^{-\pi} = 4.3\,\% .
```

So a reversed current, where it first appears, carries at most 4.3 % of the
surface current. The plane wave is the worst case: any finite source decays
faster and turns more slowly (Figure 6.3). The electrojet's spectrum lies
mostly at $k \lesssim 1/h$, because of the factor $e^{-kh}$. When
$\delta \ll h$ (a conductive earth) it behaves like a plane wave; when
$\delta \gtrsim h$ it decays faster.

Code: `depth.decay_and_phase_rates`; tests in `tests/test_depth.py` (the
identities on a fine grid in $k$, for 1, 100 and 1000 Ω m).

For a layered earth the bound does not follow, and Table 6.1 gives the
numbers instead. They stay at or below 4.7 %.

### (T2) No net earth current crosses a plane across the electrojet, at any depth

The equivalent source has $\hat J_y \propto k_x^2/k^2$ (east component,
along the electrojet). This is zero on the line $k_x = 0$ for every
$k_y \neq 0$. A layered earth answers each wavenumber separately, and the
induced current is horizontal with no $k_x$ mixing. So, at **every depth and
every period**,

```math
\int_{-\infty}^{\infty} J_{\rm east}(x, y, z)\,dx = 0 \qquad \text{for every } y .
```

The westward current under the electrojet (up to about 40 % of $I_0$,
§3.5) is balanced *at the same depth* by the eastward current of the side
loops. Nothing is left over to return deeper (Figure 6.5d).

At a coast (2.5-D), charge conservation gives
$ik_y\iint J_{\rm east}\,dx\,dz = 0$ for each $k_y \ne 0$. The total over the
plane is still zero, but depth by depth it need not be, because current
flows vertically near the coast. The FEM satisfies it to $10^{-11}$ (§7.2).

*Periodic models.* The spectral solver and the FEM are periodic along the
electrojet (period $P$ = 20 480 km). Their $k = 0$ cell adds a uniform
current: $-I_0L/(2P)$ in the spectral solver (an angular average) and
$-I_0L/P$ in the FEM (a row of electrojets). Both vanish as
$P\to\infty$. The test checks that the net current over the plane equals the
$k = 0$ cell's share alone, to $10^{-10}$, at 0, ½, 1 and 2 skin depths,
and that it halves when $P$ doubles.

Code: `depth.net_current_across_midplane`, `depth.k0_midplane_current`.

## 6.2 The depth scale

For a uniform earth the scale is $\delta$. For a layered earth we use

```math
\delta^* = 2\,\mathrm{Re}\,p, \qquad p = \frac{Z}{i\omega\mu_0} ,
```

which equals $\delta$ for a uniform earth, and is twice the centroid depth of
the in-phase current (§1.6). For PV98 at 300 s, $\delta^*$ = 113.5 km
($p$ = 56.8 − 42.1i km). $\delta^*$ is a poor scale when a thin conductive
layer sits on a resistive one (Case A at 1 h). The top layer then carries
most of the current, while $p$ is set by the deep resistive layer.

Code: `depth.effective_skin_depth`.

## 6.3 The finite electrojet in depth

![Decay and phase rates](figures/depth_theory.png)

**Figure 6.3.** (T1). (a) Decay rate $a$ and phase rate $b$ of wavenumber
$k$ in a uniform earth, times $\delta$; $ab = 1/\delta^2$ at every $k$.
(b) $|J|$ left where the phase first reverses, $e^{-\pi a/b}$. It is 4.3 %
for the plane wave and falls quickly once $k\delta \gtrsim 1$. Markers: the
electrojet's main wavenumbers $1/h$ (circles) and $\pi/L$ (squares) for
uniform earths of 1–1000 Ω m at 300 s.

![Current at depth: maps](figures/depth_maps.png)

**Figure 6.4.** Induced current at depths of 0, ½, 1 and 2 skin depths:
uniform 100 Ω m (top; $\delta$ = 87 km) and PV98 (bottom; $\delta^*$ =
114 km), $T$ = 300 s. Colour: the largest $|\mathbf J|$ over a cycle, over
its surface peak, on a log scale. Arrows: direction of Re $\mathbf J$. The
loops keep their shape and fade. Their peaks fall to 0.54, 0.30 and 0.10 of
the surface peak in the uniform earth (a plane wave: 0.61, 0.37, 0.14). In
PV98 they fall to 0.80, 0.30 and 0.04, with a weak current in the resistive
middle layer and a stronger one in the conductive half-space below 50 km.

![Current at depth: sections](figures/depth_sections.png)

**Figure 6.5.** (a, b) Re $J_{\rm east}$ on the vertical plane through the
middle of the electrojet, over its surface peak (symmetric log scale; black:
zero). Dashed lines: the PV98 layer boundaries at 20 and 50 km. (c) $|J|$
under the electrojet's centre against depth, for uniform earths of
1–1000 Ω m. Every curve lies below the plane wave $e^{-z/\delta}$; the more
resistive the earth (larger $\delta/h$), the faster it falls. (d) The current
crossing that plane within $|x| < X$ at fixed depths 0, ½, 1 and 2 $\delta$
(uniform 100 Ω m), each over its largest value. The current flowing west
under the electrojet peaks at $X \approx$ 260–360 km and is returned **at the
same depth** by $X \approx$ 10 000 km (T2). The periodic model's uniform
$k = 0$ term has been removed.

Under the electrojet (a), the current flows west (blue) to about 2.8 $\delta$.
Its sign changes only where Re $J_{\rm east}$ has fallen below 0.1 % of the
surface value. In PV98 (b) the change comes at 1.75 $\delta^*$, at 0.4 %.

## 6.4 Numbers

**Table 6.1.** Depth of the induced current under the electrojet's centre
(0, 0), and in a side loop (800 km north), in units of $\delta$ (uniform) or
$\delta^*$ (layered). $z_{50}$ and $z_{90}$: depths above which 50 % and 90 %
of $\int |\mathbf J|\,dz$ lies, with $|\mathbf J|$ the largest over a cycle.
For a plane wave in a uniform earth they are $\ln 2$ = 0.69 and $\ln 10$ =
2.30. *First reversal*: where the phase of $J_{\rm east}$ has turned by $\pi$
from its phase at the depth of largest $|J_{\rm east}|$, and $|J_{\rm east}|$
there over that largest value. The plane wave gives $\pi$ and 4.3 %.

| Earth | $T$ (s) | $\delta$, $\delta^*$ (km) | centre: $z_{50}$, $z_{90}$ | centre: first reversal | loop: $z_{50}$, $z_{90}$ |
|---|---|---|---|---|---|
| uniform 1 Ω m | 300 | 8.7 | 0.69, 2.27 | 3.15, 4.2 % | 0.69, 2.28 |
| uniform 10 Ω m | 300 | 27.6 | 0.67, 2.22 | 3.20, 3.7 % | 0.69, 2.28 |
| uniform 100 Ω m | 60 | 39.0 | 0.65, 2.17 | 3.22, 3.4 % | 0.69, 2.28 |
| uniform 100 Ω m | 300 | 87.2 | 0.60, 2.02 | 3.28, 2.3 % | 0.69, 2.28 |
| uniform 100 Ω m | 3600 | 302.0 | 0.44, 1.63 | 3.34, 0.87 % | 0.61, 2.15 |
| uniform 1000 Ω m | 300 | 275.7 | 0.45, 1.66 | 3.34, 0.94 % | 0.62, 2.11 |
| PV98 | 60 | 44.9 | 0.42, 2.02 | 2.57, 4.7 % | 0.44, 2.07 |
| PV98 | 300 | 113.5 | 0.64, 1.46 | 1.95, 4.6 % | 0.67, 1.54 |
| PV98 | 3600 | 285.3 | 0.51, 1.48 | 2.67, 1.4 % | 0.62, 1.75 |
| Case A | 300 | 12.3 | 0.42, 0.77 | 124, $10^{-5}$ | 0.44, 0.80 |
| Case B | 300 | 224.2 | 0.53, 0.72 | 0.84, 4.0 % | 0.53, 0.72 |

The full table (every earth at 60, 300 and 3600 s, and the electrojet's end)
is written to `outputs/depth/depth_metrics.md` by the script.

What it shows:

- **Uniform earths.** Half the current lies within 0.45–0.69 $\delta$, and 90 %
  within 1.6–2.3 $\delta$. The finite source is always shallower than the
  plane wave, and more so the larger $\delta/h$ (T1). The first reversal
  carries 0.3–4.3 % of the peak, at 3.1–3.3 $\delta$. In the side loops the
  current is as deep as a plane wave's.
- **PV98.** 90 % within 1.5–2.0 $\delta^*$. The first reversal carries
  4.6–4.7 %, slightly more than the plane-wave bound, which layered earths
  need not obey.
- **Case B (resistive over conductive).** The current lies in the conductive
  half-space below 100 km, so $|J|$ peaks there, not at the surface. Measured
  from that peak, the reversal carries 2.8–4.3 %. Measured from the surface,
  the reversed current would be *larger* than the small current in the
  resistive top layer. That is why the table measures from the peak.
- **Case A (conductive over resistive).** The 10 km top layer carries the
  current; nothing turns before the resistive basement has damped it to
  $10^{-5}$.

## 6.5 Limits

- Layered earths and the Fukushima-equivalent source only, as in §3. The coast
  and the shelf are in §7.
- $|\mathbf J|$ in the maps is the largest over a cycle (the semi-major axis of
  the polarization ellipse; `depth.semi_major`). The sections show one
  instant (Re), so a sign change there marks a phase of $\pi/2$ or more, not
  necessarily a reversal.

Code: `src/electrojet_cim/depth.py` (`effective_skin_depth`,
`decay_and_phase_rates`, `plane_wave_transfer`, `semi_major`,
`depth_quantiles`, `first_reversal`, `current_profiles`),
`spectral.sheet_fields_at_depths` (one layer recursion, many depths); figures
and table: `scripts/make_depth_figures.py` (about 6 min; `--reuse` replots
from the cache in seconds). Tests: `tests/test_depth.py`.
