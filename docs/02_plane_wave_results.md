# 2. Plane-wave results: Cases A, B and C

[← 1. Theory](01_plane_wave_theory.md) · [Contents](README.md) · [3. Electrojet status →](03_electrojet_cim_status.md)

All numbers come from the closed-form expressions in [§1](01_plane_wave_theory.md)
with $H_0 = 1\ \mathrm{A\,m^{-1}}$. Regenerate everything with
`make docs-figures`; the tables are written to `outputs/return_current/*.csv`.

## 2.1 Earth models

| Case | Description | $\rho_1$ (Ω m) | $\rho_2$ (Ω m) | $d$ | Source |
|---|---|---|---|---|---|
| A | Conductive over resistive ("sea over crust") | 10 | 3000 | 10 km | Chakraborty & Boteler (draft), §3, Fig. 1 |
| B | Resistive over conductive ("crust over mantle") | 3000 | 10 | 100 km | Chakraborty & Boteler (draft), §3, Fig. 1 |
| C | Uniform | 100 | 100 | — | Our illustrative value (draft Fig. 10 uses 1000) |

> **Open question for David:** the uniform-case resistivity (100 Ω m) is our own
> choice. The draft's Table 1 only requires $\rho_1 = \rho_2$, but its Fig. 10
> uses 1000 Ω m. Should Case C switch to 1000 Ω m? None of the invariance
> results depends on it, but the figures and captions do.

Cases A and B were checked against the draft (§3, Fig. 1, eqs. 6-12). In
the thin-layer limit they give transfer-function phases of 0° (A, GIC follows
$B$) and 90° (B, GIC follows $dB/dt$). At finite contrast and $T$ = 300 s they
reach 9.9° and 81.0° (below).

## 2.2 Key numbers

| | Case A | Case B | Case C |
|---|---|---|---|
| **T = 300 s** | | | |
| skin depth $\delta_1$ / $\delta_2$ (km) | 27.6 / 477.5 | 477.5 / 27.6 | 87.2 |
| $d/\delta_1$ | 0.36 | 0.21 | — |
| phase of $J(0)$ (= phase of $Z_s$) | 9.9° | 81.0° | **45.0°** |
| current in layer 1, $I_1/H_0$ | 0.925 + 0.071i | 0.014 + 0.055i | 0.114 + 0.102i |
| current below, $I_2/H_0$ | 0.075 − 0.071i | 0.986 − 0.055i | 0.886 − 0.102i |
| **total $I_1 + I_2$** | **1 + 0i** | **1 + 0i** | **1 + 0i** |
| image depth $p = Z_s/(i\omega\mu_0)$ (km) | 6 − 35i | 112 − 18i | 44 − 44i |
| **T = 3600 s** | | | |
| phase of $J(0)$ | 12.9° | 71.8° | **45.0°** |
| $I_1/H_0$ | 0.750 + 0.163i | 0.004 + 0.007i | 0.033 + 0.032i |
| **total** | **1 + 0i** | **1 + 0i** | **1 + 0i** |

How the current divides between the layers depends strongly on the model,
and each layer's share is complex (out of phase with $H_0$). The sum is always
exactly $H_0$, because the out-of-phase parts cancel between the layers.

## 2.3 Current density versus depth

![|J| and phase of J versus depth, T = 300 s](figures/abs_phase_300s.png)

**Figure 1.** Magnitude (a) and phase relative to $H_0$ (b) of the induced
current density $J(z)$, $T$ = 300 s. $J$ jumps at each layer interface
($J = E/\rho$ with $E$ continuous), but its phase is continuous and rotates
steadily with depth. In the uniform case it starts at exactly 45°.

## 2.4 Running integrals: why the total is in phase with $H_0$

![Cumulative Re and Im of J, T = 300 s](figures/cumulative_J_re_im_300s.png)

**Figure 2.** Running depth integrals of $\mathrm{Re}\,J$ (a) and
$\mathrm{Im}\,J$ (b), normalised by $H_0$, at $T$ = 300 s. By Ampère's law the
integral to depth $z$ is $H_0 - H(z)$. The real part tends to $H_0$ and the
imaginary part to zero, so the total current is in phase with $H_0$ even
though $J$ at the surface leads $H_0$. The curves are trapezoidal integrals;
the tests check them against the exact $H_0 - H(z)$ at every depth.

## 2.5 The phasor of $J$ versus depth

![Complex phasor of J versus depth, T = 300 s](figures/helical_J_3d_300s.png)

**Figure 3.** Each arrow represents the complex phasor amplitude of the
current density at a given depth, decomposed into real and imaginary parts.
The apparent rotation with depth is a rotation in the complex-amplitude (phase)
plane, not a physical rotation of the current's spatial direction. The current
remains horizontal and unidirectional at every depth; only its phase lag
relative to the surface driving field, and its magnitude, change with depth.

## 2.6 How deep must a model go? (correction to earlier notes)

| T | Case | $\lvert I_{\text{fin}}\rvert/\lvert H_0\rvert$ | phase error | complex error $\lvert I_{\text{fin}} - H_0\rvert/\lvert H_0\rvert$ |
|---|---|---|---|---|
| 300 s | A | 99.0 % | +3.2° | **5.6 %** |
| 300 s | B | 100.0 % | +0.03° | 0.07 % |
| 300 s | C | 103.1 % | −0.5° | 3.2 % |
| 3600 s | A | 83.5 % | +11.8° | 25 % |
| 3600 s | B | 106.7 % | +5.7° | 12 % |
| 3600 s | C | 85.6 % | +21.3° | 37 % |

$I_{\text{fin}}$ is the current integrated over a 300 km domain.

![Convergence of the finite-domain total current](figures/capture_convergence.png)

**Figure 4.** Complex relative error of the current integrated over a finite
domain versus domain depth $z_{\max}$, at $T$ = 300 s (a) and 3600 s (b). The
dashed lines mark the 300 km domain and a 2 % error. The error decays on the
scale of the skin depth of the deepest layer that carries current, which
grows as $\sqrt{T}$.

The earlier working notes said a 300 km domain is "comfortably many skin
depths deep for all three cases" at $T$ = 300 s. That holds for Case B
(10.9 $\delta_2$) but not for Case A. Its 3000 Ω m substratum has
$\delta_2$ = 477 km, so 300 km is only 0.63 $\delta_2$. The 99.0 % magnitude
looks converged, but the phase is off by 3.2°. The infinite-depth totals are
exact either way. Only truncated simulations need the deeper domain.

## 2.7 One hour period

| | |
|---|---|
| ![](figures/abs_phase_3600s.png) | ![](figures/cumulative_J_re_im_3600s.png) |

![](figures/helical_J_3d_3600s.png)

**Figures 5-7.** As Figures 1-3, for $T$ = 3600 s. Skin depths are
$\sqrt{12} \approx 3.5$ times larger, so the 300 km domain no longer contains
the decay (see Figure 4). The running integrals have not settled at the bottom
of the plot. The infinite-depth totals are still exactly $H_0$.

## 2.8 What is verified, and how

| Claim | Test (in `tests/`) | Tolerance |
|---|---|---|
| $I_{\text{total}} = H_0$ for any $\rho_1, \rho_2, d, T$ | `test_invariance_holds_over_wide_parameter_sweep` (500 random earths) and the handoff's own tests | $10^{-8}$ |
| $\int_0^z J = H_0 - H(z)$ at every depth | `test_finite_total_equals_H0_minus_H_at_every_depth` | $10^{-10}$ |
| Surface impedance matches the layered recursion | `test_fields_continuous_at_interface_and_impedances_consistent` | $10^{-12}$ rel. |
| Uniform earth: 45°, and the closed-form Re/Im running integrals | `test_uniform_case_surface_phase_is_45_degrees`, `test_uniform_running_integral_closed_form` | $10^{-6}$ °, $10^{-12}$ |
| Current centroid $= p$ | `test_current_centroid_depth_equals_cim_image_depth` | $10^{-4}$ rel. |
| Plotted (trapezoidal) curves match the exact integral | `test_trapezoid_curve_matches_exact_running_integral` | $2\times10^{-4}\,H_0$ |
| Layer split matches the validated prototype | `test_layer_breakdown_matches_reference` | $10^{-5}$ |
| Every figure is legible on A4 at 100 % | `test_figure_is_print_legible` | text ≥ 6.5 pt, width ≤ 174 mm |
