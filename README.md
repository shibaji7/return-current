# In Search of Return Currents: computational toolkit

Code, tests and figures for the *In Search of Return Currents* work
(S. Chakraborty and D. H. Boteler). Where does the current induced in the
earth by a geomagnetic disturbance close? For a plane-wave source over a
layered earth, the depth-integrated induced current equals the surface
magnetic field $H_0$ exactly (Ampère's law), whatever the conductivity
structure or period. The current closes in large horizontal loops; it does not
return vertically at depth.

**Start with [`docs/`](docs/README.md)**: the shareable write-up with the
equations, figures and results.

## Layout

| Path | What it holds | In git? |
|---|---|---|
| `src/return_current/` | Two-layer plane-wave model: fields, current density, closed-form totals, figures | yes |
| `src/return_current/configs/*.toml` | Constants, the Case A/B/C parameters, figure and style settings | yes |
| `src/electrojet_cim/` | Finite electrojet with field-aligned currents (Pirjola & Viljanen 1998): complex image method, an exact 2-D Fourier layered-earth reference, the current's depth structure (`depth.py`), local 1-D approximations at a coast (`local.py`), a thin-sheet model of the sea on real bathymetry (`thin_sheet.py`, `bathymetry.py`) and 3-D illustration helpers (`illustrate.py`) | yes |
| `src/induction_fem/` | 1-D (P1/P2) and 2-D (Q1, E-polarization) finite elements: layered earths and an ocean-continent coast; 2.5-D finite electrojet over a layered earth, and over a straight coast or a continental shelf (coupled TE–TM), with sea-floor electric fields and depth slices; feasibility study in `docs/05`, shelf in `docs/07` | yes |
| `scripts/` | `make_all_figures.py` (CLI), `make_a4_proof.py`, `verify_checks.py`, electrojet scripts | yes |
| `tests/` | Acceptance criteria and physics cross-checks (`pytest`) | yes |
| `docs/` | Shareable Markdown (equations render on GitHub) and figure copies | yes |
| `outputs/` | Generated figures (PNG 300 dpi + vector PDF) and CSV tables | no (regenerate) |
| `data/` | External data the scripts download (NOAA ETOPO1 bathymetry) | no (re-downloaded) |
| `private/` | Papers (PDF), meeting notes, handoff specs, the original prototype | **no, never** |
| `scratch/` | Throwaway work and superseded outputs | no |

`private/`, `scratch/`, `outputs/`, `data/` and `.claude/` are git-ignored. Copyrighted
papers and internal notes must stay in `private/`.

## Setup

```bash
conda env create -f environment.yml      # creates "retcur" and installs this package (editable)
conda activate retcur
```

`environment.yml` lists the direct dependencies (numpy, matplotlib, pillow,
pytest). `environment.lock.yml` pins the exact versions last tested
(Python 3.14, numpy 2.5, matplotlib 3.11); refresh it with `make env-lock`.

## Use

```bash
make test          # full test suite
make verify        # plain-print acceptance checks
make figures       # paper-facing figures + CSV tables -> outputs/
make figures-all   # ... plus the E(z) diagnostic figures
make docs-figures  # regenerate and copy the paper figures into docs/figures/
make proof         # true-size A4 proof PDFs, to check legibility at 100 % zoom
make help          # everything else
```

Or call the script directly, e.g.
`python scripts/make_all_figures.py --periods 300 3600 --zmax 3e5 --skip-cim`.

```python
from return_current import two_layer_fields, total_current_infinite, total_current_finite, CASE_A

total_current_infinite(CASE_A.rho1, CASE_A.rho2, CASE_A.d, T=300.0)      # -> (1+0j) == H0
total_current_finite(CASE_A.rho1, CASE_A.rho2, CASE_A.d, 300.0, zmax=3e5) # what a 300 km domain captures
```

## Figures

Every figure is drawn at its final printed size: 174 mm wide (journal double
column, fits A4), Arial/Helvetica-metric sans serif, 7-8 pt text and nothing
under 6.5 pt (enforced by the tests). Each one is saved as a vector PDF
(TrueType fonts embedded) for the manuscript and a 300 dpi PNG for slides and
Markdown. Case colours are validated colour-blind-safe, and each case also
has its own line style, so the figures survive greyscale print. Do not
rescale them in LaTeX; change the size in `configs/style.toml` instead.

Paper-facing figures use the current density $J$ only. The $E(z)$ versions are
internal diagnostics (`--include-e-diagnostics`), following D. Boteler's
decision of 2026-07-08 that the depth integral of $E$ has no physical meaning.

## Numerical notes

- **Closed form vs trapezoid.** Total currents (`total_current_*`,
  `layer_current_breakdown`) and the running integral
  `ampere_cumulative_current` $= H_0 - H(z)$ are exact closed forms. The
  plotted cumulative curves use trapezoidal integration on a grid that
  resolves the layer interface. The tests check them against the exact running
  integral at every depth (error < $2\times10^{-4}\,H_0$).
- **Overflow.** The prototype's $a\,e^{k_1 z}$ overflowed to `nan` once
  $d/\delta_1 \gtrsim 700$. It is now evaluated as $r\,e^{k_1(z-2d)}$, which is
  algebraically identical and finite everywhere.
- **Domain depth scales with period.** Skin depths grow as $\sqrt{T}$. A
  300 km domain captures Case B to 0.07 % at $T$ = 300 s, but Case A only to
  5.6 % (its 3000 Ω m substratum has a 477 km skin depth) and nothing to 2 %
  at $T$ = 3600 s. The magnitude ratio $|I_{fin}|/|I_{inf}|$ hides this phase
  error, so the CSV tables also report the complex relative error and a
  `converged` flag. For period sweeps, scale `--zmax` with $\sqrt{T}$ or use
  the infinite-depth closed form.

## Status of `electrojet_cim`

Rebuilt from Pirjola & Viljanen (1998) and validated. See
[`docs/03_electrojet_cim_status.md`](docs/03_electrojet_cim_status.md).

* `field_from_U_current`: complex image method applied to the
  Fukushima-equivalent horizontal current system. It gives surface fields only.
* `field_from_exact_U_current` and `u_current_solution`: the exact
  quasi-static layered-earth solution by a 2-D Fourier transform. It gives
  fields and earth currents at any depth.
* `tests/test_equivalence.py` checks Fukushima's theorem against the true
  U-current geometry. It also checks the image implementation against the
  Fourier image kernel, and the CIM against the exact solution (1-2 % for
  PV98's case) and against the closed forms of Viljanen et al. (1999).
  Deliberately broken images must fail. `scripts/cim_accuracy_table.py`
  prints the CIM's accuracy for six earths and three periods.

Figures: `make electrojet-figures`.

## License

MIT; see [`LICENSE`](LICENSE). The license covers the code and the
documentation in this repository.
