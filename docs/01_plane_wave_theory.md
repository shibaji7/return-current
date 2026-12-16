# 1. Plane-wave induction in a two-layer earth: theory

[← Contents](README.md) · [2. Results →](02_plane_wave_results.md)

This note collects the equations behind the plane-wave part of *In Search of
Return Currents*. It states each result, says how it was obtained, and names
the test in this repository that checks it numerically.

## 1.1 Set-up and conventions

- $z$ is depth, positive **downward**, with $z = 0$ at the surface.
- Single frequency, time dependence $e^{+i\omega t}$, $\omega = 2\pi/T$. Positive phase means **lead**.
- Quasi-static: displacement currents neglected (valid at GIC periods, seconds to hours).
- Horizontally uniform (plane-wave) source, so the fields are horizontal and depend on $z$ only: $E = E_x(z)$, $H = H_y(z)$, $J = \sigma E$. There is no vertical current anywhere ($E_z = 0$).
- The total surface field $H(0) = H_0$ is the phase reference ($H_0$ real; $1\ \mathrm{A\,m^{-1}}$ in all figures). $H_0$ is the **total, measured** surface field. For a plane wave it is twice the incident (external) field over any layered earth (Boteler & Pirjola 2003, Appendix), so everything below that is "equal to $H_0$" is twice the external field.

Faraday's and Ampère's laws reduce to

```math
\frac{dE}{dz} = -\,i\omega\mu_0\,H, \qquad \frac{dH}{dz} = -\,\sigma E = -\,J,
\qquad\Rightarrow\qquad \frac{d^2E}{dz^2} = i\omega\mu_0\sigma\,E .
```

For a uniform medium of resistivity $\rho = 1/\sigma$:

```math
k = \sqrt{\frac{i\omega\mu_0}{\rho}} = \frac{1+i}{\delta}, \qquad
Z = \frac{i\omega\mu_0}{k} = \sqrt{i\omega\mu_0\rho}, \qquad
\delta = \sqrt{\frac{2\rho}{\omega\mu_0}} .
```

Here $k$ is the propagation constant, $Z$ the intrinsic impedance ($E = ZH$
for a downward-decaying wave) and $\delta$ the skin depth.

## 1.2 Two-layer solution

Layer 1 ($0 \le z \le d$, resistivity $\rho_1$) lies over a half-space
($z > d$, $\rho_2$). Only the decaying solution exists in the half-space, and
$E$ and $H$ are continuous at $z = d$. With

```math
r = \frac{Z_2 - Z_1}{Z_2 + Z_1}, \qquad a = r\,e^{-2k_1 d},
```

the fields are

```math
\begin{aligned}
E_1(z) &= Z_1 H_0\,\frac{e^{-k_1 z} + a\,e^{k_1 z}}{1 - a}, &
H_1(z) &= H_0\,\frac{e^{-k_1 z} - a\,e^{k_1 z}}{1 - a}, & 0 \le z \le d,\\[4pt]
E_2(z) &= E_1(d)\,e^{-k_2 (z-d)}, &
H_2(z) &= H_1(d)\,e^{-k_2 (z-d)}, & z > d,
\end{aligned}
```

with $J = E/\rho$ in each layer. These are Boteler & Pirjola (2003), eqs. (3)-(8)
and (16), with their seafloor impedance equal to $Z_2$. A literature check
found them identical, including the $e^{+i\omega t}$ convention. The surface impedance $Z_s = E(0)/H_0 = Z_1 (1+a)/(1-a)$ equals the
standard layered-earth recursion
$Z_s = Z_1\,(Z_2 + Z_1\tanh k_1 d)/(Z_1 + Z_2\tanh k_1 d)$, which is eq. (17) of
the Chakraborty & Boteler draft.
`test_fields_continuous_at_interface_and_impedances_consistent` checks this
against an independent implementation of the recursion, along with $E$/$H$
continuity at $z = d$ and $E_2/H_2 = Z_2$.

**$E$ is continuous at $z = d$, but $J = E/\rho$ jumps by the factor
$\rho_1/\rho_2$** (300 or 1/300 for Cases A and B). The phase of $J$ is
continuous.

*Numerical note.* As written, $a\,e^{k_1 z}$ overflows to `inf × 0 = nan`
once $d/\delta_1 \gtrsim 700$. The code evaluates it as the identical
$r\,e^{k_1(z-2d)}$, which stays finite
(`test_no_overflow_for_thick_conductive_top_layer`).

## 1.3 Result 1: the total induced current equals $H_0$

Integrate Ampère's law $J = -dH/dz$ from the surface to depth $z$:

```math
\boxed{\;\int_0^{z} J(z')\,dz' \;=\; H_0 - H(z)\;}
```

In any lossy earth $H(z) \to 0$ as $z \to \infty$, so

```math
\boxed{\;I_{\text{total}} = \int_0^{\infty} J\,dz = H_0\;}
```

for **any** one-dimensional conductivity profile and any period. The total
current is equal to $H_0$, not merely proportional to it, so it is exactly in
phase with the surface field. It is a horizontal sheet current (A/m) that
closes in large horizontal loops. Nothing returns vertically.

The argument is classical. Boteler & Pirjola (2003, Appendix, after Kaufman &
Keller 1981) use it to show that the sheet currents induced in the layers
cancel the incident field at depth. Boteler (1990, after Price 1962) notes that
induced currents "flow in closed horizontal loops". Boteler et al. (2024) make
the qualitative "no return current at depth" point for submarine cables. Here
we state the depth-integrated current explicitly and follow its phase. One
corollary: since $H(z)$ is the current flowing below $z$, the transfer
function $H_d/H_0$ (Boteler & Pirjola 2003, eq. 13) is exactly the fraction
of the total current that flows beneath layer 1.

The code does not assume this result. It integrates each layer in closed form,

```math
I_1 = \frac{Z_1 H_0}{\rho_1 (1-a)}\left[\frac{1-e^{-k_1 d}}{k_1} + a\,\frac{e^{k_1 d}-1}{k_1}\right],
\qquad
I_2 = \frac{E_1(d)}{\rho_2\,k_2},
```

and adds them. The tests check that $I_1 + I_2 = H_0$ to $10^{-8}$ for 500
random earths with $\rho$ from 0.1 to $10^5\ \Omega$ m, $d$ from 0 to
1000 km and $T$ from 1 s to 1 day. They also check that the finite-depth
integral equals $H_0 - H(z_{\max})$ to $10^{-10}$ at random depths in both
layers (`test_invariance_holds_over_wide_parameter_sweep`,
`test_finite_total_equals_H0_minus_H_at_every_depth`). The split between
layers is not invariant. At $T$ = 300 s the top layer carries
$I_1 = 0.93$ (Case A), $0.01$ (Case B) and $0.11$ (Case C) of $H_0$; see
[Results](02_plane_wave_results.md).

## 1.4 Result 2: uniform earth, closed form

For $\rho_1 = \rho_2 = \rho$ the solution is $H(z) = H_0 e^{-kz}$, and:

**Surface phase is exactly 45°.** $Z = \sqrt{i\omega\mu_0\rho}$ and
$\sqrt{i} = e^{i\pi/4}$, so $\arg E(0) = \arg J(0) = 45°$ for every $\rho$,
$T$ and nominal "layer thickness". This is an algebraic identity
(`test_uniform_case_surface_phase_is_45_degrees`).

**Running integral.** With $u = z/\delta$,

```math
\frac{1}{H_0}\int_0^{z} J\,dz' = 1 - e^{-(1+i)u}
\quad\Longrightarrow\quad
\begin{cases}
\mathrm{Re}: & 1 - e^{-u}\cos u,\\
\mathrm{Im}: & e^{-u}\sin u .
\end{cases}
```

- The **real part** rises to a maximum of $1 + e^{-3\pi/4}/\sqrt{2} \approx 1.067$ at $z = \tfrac{3\pi}{4}\delta$, then settles to 1.
- The **imaginary part** is positive near the surface, peaks, **changes sign at $z = \pi\delta$**, and then decays to 0.
- Both approach their limits as $e^{-z/\delta}$, oscillating with depth.

`test_uniform_running_integral_closed_form` checks all of this. It also
explains the overshoot seen in finite domains: for Case C at $T$ = 300 s,
$\delta$ = 87.2 km and a 300 km domain ends at $u = 3.44$, just past the
sign change. There the real part is
$1 - e^{-3.44}\cos 3.44 = 1.031$: the "103.1 % captured" of the earlier
notes.

## 1.5 Reconciling 45° at the surface with 0° for the total

The surface electric field (and $J(0)$) leads $H_0$ by 45° in a uniform earth
(by about 10° and 81° in Cases A and B at 300 s). Yet the depth-integrated
current is exactly in phase with $H_0$. Both statements are true. $J(z)$
rotates in phase as it decays with depth, by one radian (57°) per skin depth
in a uniform earth. In the running integral, the imaginary contributions from
shallow depths (positive) and from depths beyond $\pi\delta$ (negative)
cancel. The real contributions add up to $H_0$. The figures plot the running
integrals of $\mathrm{Re}\,J$ and $\mathrm{Im}\,J$ separately to show this
directly.

The phasor ("helical") figure draws $J$ at each depth as an arrow in the
complex $(\mathrm{Re}, \mathrm{Im})$ plane. **The rotation in that figure is
a rotation of phase, not of direction.** The current is horizontal and points
the same way at every depth; only its amplitude and its phase lag behind the
surface field change.

## 1.6 Result 3: the current's centroid is the CIM image depth

Pirjola & Viljanen (1998, p. 1439, citing Weidelt 1972) note that "the real and
imaginary parts of the complex skin depth correspond to the central depths of
the in-phase and out-of-phase currents". In 1-D this follows exactly, in two
lines. Integrating by parts and then using Faraday's law gives, for any 1-D
layering,

```math
\int_0^\infty z\,J\,dz = \int_0^\infty H\,dz = \frac{E(0)}{i\omega\mu_0}
\qquad\Longrightarrow\qquad
\boxed{\;\frac{\int_0^\infty z\,J\,dz}{\int_0^\infty J\,dz} = \frac{Z_s}{i\omega\mu_0} = p\;}
```

The current-weighted (complex) mean depth of the induced current is
exactly the complex image depth $p$ of the complex image method (CIM; Thomson
& Weaver 1975, Boteler & Pirjola 1998, Pirjola & Viljanen 1998). Because
$\int \mathrm{Im}\,J\,dz = 0$, the real part has a clean meaning:
$\mathrm{Re}\,p = \int z\,\mathrm{Re}\,J\,dz \big/ \int \mathrm{Re}\,J\,dz$ is
exactly the centroid depth of the in-phase current, a quantitative "depth of
the return current". The CIM image current sits at the centroid of the real
induced current, which connects this plane-wave analysis to the electrojet
stage (`test_current_centroid_depth_equals_cim_image_depth`). For a uniform earth
$p = 1/k = \delta(1-i)/2$. At $T$ = 300 s, $\mathrm{Re}\,p$ = 6 km (A),
112 km (B) and 44 km (C).

## 1.7 Finite computational domains

A model truncated at $z_{\max}$ captures $H_0 - H(z_{\max})$, not $H_0$.
The error $|H(z_{\max})|/|H_0|$ decays on the scale of the skin depth of the
deepest layer that carries current. That skin depth grows as $\sqrt{T}$, so
**the domain depth must grow with period**.

Judge the error by the complex difference, not the magnitude ratio
$|I_{\text{fin}}|/|I_{\text{total}}|$. Case A at $T$ = 300 s in a 300 km
domain captures 99.0 % in magnitude but has a +3.2° phase error, a 5.6 %
complex error. Its 3000 Ω m substratum has a 477 km skin depth, deeper than
the domain. See the convergence figure in [Results](02_plane_wave_results.md).
