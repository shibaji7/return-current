# In Search of Return Currents: working notes

*S. Chakraborty and D. H. Boteler. Shared working document; equations render
on GitHub.*

## The question

When a geomagnetic disturbance drives currents in the earth, and GIC in
power lines and submarine cables, where does the "return" current flow? Is
there a return path at depth, like the return conductor of a circuit, or
somewhere else?

## The answer so far

**For a plane-wave source over any layered earth, the induced current
integrated over all depth is exactly the surface magnetic field $H_0$, in
magnitude and in phase.** It follows from Ampère's law alone:

```math
\int_0^{\infty} J(z)\,dz \;=\; H(0) - H(\infty) \;=\; H_0 .
```

It does not depend on the conductivity structure or the period. The current
is horizontal at every depth and closes in large horizontal loops. Nothing
returns vertically. The surface electric field can lead $H_0$ by anything
from 0° to 90° (exactly 45° in a uniform earth), because $J(z)$ rotates in
phase as it decays with depth. The in-phase and out-of-phase contributions
from different depths add up to exactly $H_0$.

![Running integrals of Re J and Im J](figures/cumulative_J_re_im_300s.png)

## Contents

1. [**Plane-wave theory**](01_plane_wave_theory.md): two-layer solution,
   the Ampère invariance, the uniform-earth closed form (45° at the surface,
   running integral), and a short proof that the current's centroid depth is
   the complex image depth $p$ of the CIM.
2. [**Plane-wave results**](02_plane_wave_results.md): Cases A/B/C at
   $T$ = 300 s and 1 h, figures with captions, how deep a model must be, and
   what the tests verify.
3. [**Electrojet with field-aligned currents**](03_electrojet_cim_status.md):
   CIM (Pirjola & Viljanen 1998) validated against an exact layered-earth
   solution, where CIM breaks down, and where the return current flows (at
   most ~45 % of the electrojet current returns beneath it; the rest closes in
   large horizontal loops).
4. [**Literature notes**](04_literature.md): what each reference
   contributes.
5. [**Finite-element feasibility (1-D, 2-D and 2.5-D)**](05_fem_feasibility.md):
   FEM reproduces the exact layered-earth results to 0.1-0.3 %. For an
   infinite electrojet the earth returns all of the current, centred at depth
   Re $p$ but spread laterally with a $1/y^2$ tail. At an ocean-continent
   coast the ocean captures 19-89 % of the return current, depending on
   where the electrojet is. A 2.5-D version (one 2-D solve per wavenumber
   along the electrojet) reproduces the finite-electrojet map of §3.5 to
   0.35 %. A coupled TE–TM 2.5-D version puts the finite electrojet over the
   coast: the ocean captures 3-98 % of the return beneath it, and current
   crosses the coastline near the electrojet's ends. The same model maps the
   electric field at the sea floor, which the ocean screens 16-fold, and finds
   the field across the coast 2.6-2.8 times larger on land near the shore.
6. [**How deep does the induced current go?**](06_depth_structure.md): two
   exact results. A finite source decays faster than it turns, so a reversed
   current carries at most $e^{-\pi}$ = 4.3 % of the surface current in a
   uniform earth (4.7 % in PV98). And no net current crosses a plane across
   the electrojet at any depth: the return beneath it is balanced at the same
   depth by the side loops. Maps and sections with depth in skin depths.
7. [**Continental shelf, and the CIM at a coast**](07_shelf_and_cim.md): the
   2.5-D FEM with a 200 m shelf and a slope to the 4 km ocean, a sweep of
   shelf width, a test of the local (1-D) CIM against the FEM at the coast,
   and the real US Atlantic margin by a thin-sheet model on NOAA bathymetry.

## Decisions so far

- Keep the model 1-D (layered earth; plane wave, then electrojet via CIM). No 2-D/3-D structure for now (2026-07-08).
- Present everything in terms of current density $J$. The depth integral of $E$ has no physical meaning, so the $E(z)$ plots are internal diagnostics only (2026-07-08).
- Keep the phasor ("helical") figure, captioned so it cannot be read as a spatial rotation of the current (2026-07-08).

## Open questions for David

1. **Uniform case resistivity.** We use 100 Ω m; the draft's Fig. 10 uses 1000 Ω m. Should Case C use 1000 Ω m for consistency? The invariance results do not depend on it, but the figures and captions do.
2. **Boteler & Pirjola (1998, GJI 132, 31-40)**, the infinite-line-current CIM paper: could you send it, along with any image-current notes? Our infinite-line limit is checked only against our own image formulas so far (see [§3.6](03_electrojet_cim_status.md#36-not-yet-done)).
3. **Domain depth.** At $T$ = 1 h a 300 km model misses 12-37 % of the total current (complex error). Should the paper show a long-period example on a deeper domain, or just state the scaling? (See [§2.6](02_plane_wave_results.md#26-how-deep-must-a-model-go-correction-to-earlier-notes).)

## Reproducing

The code is in this repository (`src/return_current`, `src/electrojet_cim`, `src/induction_fem`). Run `make test` and
`make docs-figures`; see the [top-level README](../README.md).
