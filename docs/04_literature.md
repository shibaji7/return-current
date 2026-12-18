# 4. Literature notes

[← 3. Electrojet](03_electrojet_cim_status.md) · [Contents](README.md) · [5. FEM feasibility →](05_fem_feasibility.md)

What each reference contributes to *In Search of Return Currents*, with
equation and page numbers checked against the papers. The PDFs themselves are
not in this repository.

## 4.1 Core theory

**Boteler, D. H., & Pirjola, R. J. (2003).** Magnetic and electric fields
produced in the sea during geomagnetic disturbances. *Pure and Applied
Geophysics*, 160, 1695-1716. https://doi.org/10.1007/s00024-003-2372-6
- The two-layer plane-wave solution we use is their eqs. (3)-(8) and (16); $E$ and $H$ at the seafloor are their eqs. (11) and (13). We checked these for identity, including the $e^{+i\omega t}$ convention.
- Appendix: the total surface field is twice the incident field for any layering. Following Kaufman & Keller (1981), "the secondary field due to sheet currents flowing in earth layers exactly cancels the incident field at $z = \infty$" (p. 1716). This is the Ampère argument behind our $I_{\text{total}} = H_0$.
- Corollary (ours): $H_d/H_0$ (eq. 13) is the fraction of the total current flowing below the top layer.

**Chakraborty, S., & Boteler, D. H. (draft).** On the relationship between
geomagnetically induced currents and geomagnetic field variations.
- Source of Cases A (10 over 3000 Ω m, $d$ = 10 km) and B (3000 over 10 Ω m, $d$ = 100 km): §3, Fig. 1, eqs. 6-12. In the thin-layer limit their phases are 0° (GIC follows $B$) and 90° (GIC follows $dB/dt$); the uniform case is 45° (Table 1).
- Our surface impedance equals its eq. (17). The uniform case has no fixed resistivity in Table 1; Fig. 10 uses 1000 Ω m.
- Typos to fix before submission (a missing $i$, the exponents in eqs. 23 and 32, an undefined $p$, a wrong cross-reference) are listed in our private reading notes.

**Fukushima, N. (1976).** Generalized theorem for no ground magnetic effect of
vertical currents connected with Pedersen currents in the uniform-conductivity
ionosphere. *Report of Ionosphere and Space Research in Japan*, 30(1/2), 35-40.
- "The ground magnetic effect never appears for any distribution of vertical currents into and out of the ionosphere with uniform conductivity" (p. 38), provided inflow equals outflow.
- Assumptions: uniform Pedersen conductance; straight, vertical, semi-infinite field-aligned currents; Hall currents disregarded; steady currents with no earth induction.
- The correction for curved field lines adds the field of system B1 (p. 40). The plane model uses $z$ upward, opposite to ours.

**Pirjola, R., & Viljanen, A. (1998).** Complex image method for calculating
electric and magnetic fields produced by an auroral electrojet of finite
length. *Annales Geophysicae*, 16, 1434-1444.
- CIM image depth $p = Z/(i\omega\mu_0)$ (eq. 1). Vertical currents need the different eq. (2), which they avoid by proving (Appendix) that a vertical current plus its radial spreading gives zero total surface $B$ and horizontal $E$.
- This extends Fukushima to induction: the equivalence holds for the total horizontal $E$, "with the accuracy of neglecting the displacement currents" (p. 1436).
- "The real and imaginary parts of the complex skin depth correspond to the central depths of the in-phase and out-of-phase currents" (p. 1439). In 1-D we show this is exact ([§1.6](01_plane_wave_theory.md#16-result-3-the-currents-centroid-is-the-cim-image-depth)).
- Validation case: $L$ = 1000 km, $h$ = 110 km, 1 MA, $T$ = 300 s, three-layer earth, $p = 57 - 42i$ km.

**Viljanen, A., Pirjola, R., & Amm, O. (1999).** Magnetotelluric source effect
due to 3D ionospheric current systems using the complex image method for 1D
conductivity structures. *Earth, Planets and Space*, 51, 933-945.
- The Appendix (eqs. A.1-A.3) gives the surface $B$ and $E$ of PV98's U-current in closed form, without the vector potential, for an electrojet from $(x_0, y_0)$ to $(x_0, y_1)$. Each image follows from $h \to h + 2p$ with a sign change.
- Two signs are misprinted: $B_z$ in (A.2b) and $B_y$ in (A.3b). With them reversed the formulas equal our CIM to $10^{-12}$ ([§3.3](03_electrojet_cim_status.md#33-implementation)).
- The body builds 3-D ionospheric systems (a westward travelling surge, a Harang discontinuity, an omega band and a giant pulsation) from such elements on a 50 km grid.

**Boteler, D. H. (1990).** Electromagnetic induction in the earth due to
stationary and moving sources. *Pure and Applied Geophysics*, 134(4),
511-526; erratum 135(1), 165 (1991).
- Generalised impedance for a source of horizontal wavenumber $\nu$.
- When the skin depth is under a sixth of a wavelength, "currents only flow in one direction with no significant return currents at depth" (p. 520). Induced currents "flow in closed horizontal loops" (p. 515, after Price 1962).
- The erratum corrects eq. (7) to $-\sin^2\theta_r$.

**Archer, M., Southwood, D., Zhang, S., Sun, Q., & Heyns, M. (2026).**
Characterising mesoscale magnetopause surface waves within
magnetosphere-ionosphere-ground coupling. *Annales Geophysicae*, 44, 595-630.
https://doi.org/10.5194/angeo-44-595-2026
- States Fukushima's conditions precisely: semi-infinite FACs, straight vertical field lines, uniform Pedersen conductance (pp. 597, 608).
- In their model only the semi-infinite condition fails, yet cancellation holds "to within 1 nT" (p. 609). The ±14° spread in rotation angle is *not* caused by violating the theorem (p. 609).
- Caution: parts of the paper use $e^{-i\omega t}$; conjugate before reusing their complex skin depth.

## 4.2 Submarine cables and earth-current closure

**Boteler, D. H., Chakraborty, S., Shi, X., Hartinger, M. D., & Wang, X.
(2024).** An examination of geomagnetic induction in submarine cables.
*Space Weather*, 22(2), e2023SW003687. https://doi.org/10.1029/2023SW003687
- §2.1 already argues qualitatively that there is no return current at depth and that induced currents flow in large horizontal loops corresponding to image currents. Our $I_{\text{total}} = H_0$ makes this quantitative for any 1-D layering.
- Sea-over-earth transfer functions (eqs. 13-14) are our two-layer model. The coast effect (Fig. 3) is where currents actually turn vertical.

**Boteler, D. H., Chakraborty, S., Shi, X., Hartinger, M. D., & Wang, X.
(2023).** Transmission line modelling of geomagnetic induction in the
ocean/Earth conductivity structure. *International Journal of Geosciences*,
14(8), 767-791. https://doi.org/10.4236/ijg.2023.148041
- In the thin-sheet / transmission-line picture, vertical leakage current is confined to an adjustment distance $1/\gamma$ (hundreds of km) from lateral boundaries. Far from them the current is purely horizontal. This is the controlled exception to "no vertical return".

**Chakraborty, S., et al. (2022).** Modeling geomagnetic induction in submarine
cables. *Frontiers in Physics*, 10, 1022475.
https://doi.org/10.3389/fphy.2022.1022475
- The SCUBAS implementation of the layered transfer function and the Atlantic reference conductivity model, a candidate for a realistic-profile example.

**Chakraborty, S., et al. (2026).** Validating SCUBAS predictions of
geomagnetically induced voltage in submarine cables using legacy superstorm
observations. *Space Weather*, 24(6), e2025SW004843.
https://doi.org/10.1029/2025SW004843
- The 1-D plane-wave model reproduces TAT-1 and TAT-8 voltages. The largest errors come during structured electrojet intervals, which motivates the electrojet stage.

## 4.3 Still needed

- **Boteler, D. H., & Pirjola, R. J. (1998).** The complex-image method for calculating the magnetic and electric fields produced at the surface of the Earth by the auroral electrojet. *Geophysical Journal International*, 132, 31-40. This is the infinite-line CIM paper that PV98 extend; we need it for the electrojet limit check.
- **Fukushima (1969)**, *Rep. Ionos. Space Res. Japan*, 23, 219: the original equivalence figure.

## 4.4 Notation pitfalls across these papers

- Seawater conductivity is quoted as 3, 3.33 and 4 S/m in different papers. Pick one value and state it.
- $Z$ means two things in the SCUBAS papers: the intrinsic impedance (Ω) and the transmission-line series impedance (Ω/km). $U_C$ is the cable voltage in one paper and the coast potential in another.
- $E_x = Z H_y$ in our component pairing; the same physics written as $E_y = -Z H_x$ changes signs in printed formulas.
