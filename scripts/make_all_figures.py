"""Generate every figure and summary table.

Paper-facing output (J only) goes to ``outputs/return_current/``; E(z)
diagnostics go to ``outputs/return_current/diagnostics/`` only with
``--include-e-diagnostics``. Finite-electrojet (CIM) figures go to
``outputs/electrojet_cim/`` unless ``--skip-cim`` (placeholder physics; see
README). ``--docs`` copies the paper-facing return-current PNGs into
``docs/figures/`` (tracked by git, for sharing); electrojet figures are never
copied until that module is validated.

    python scripts/make_all_figures.py
    python scripts/make_all_figures.py --periods 300 3600 --include-e-diagnostics --docs
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from return_current.cases import all_cases  # noqa: E402
from return_current.config import plotting_config  # noqa: E402
from return_current.currents import CurrentCaptureRow, total_current_summary  # noqa: E402
from return_current.plotting import _period_tag, build_all_figures, figure_captions  # noqa: E402

_PLOTTING = plotting_config()["plotting"]
DOCS_FIGURES = PROJECT_ROOT / "docs" / "figures"


def write_capture_csv(rows: list[CurrentCaptureRow], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "case", "T_s", "zmax_m",
            "I_inf_re", "I_inf_im", "I_fin_re", "I_fin_im",
            "fraction_captured_percent", "phase_error_deg", "relative_error", "converged",
        ])
        for r in rows:
            writer.writerow([
                r.case, f"{r.T:g}", f"{r.zmax:g}",
                f"{r.infinite_current.real:.12g}", f"{r.infinite_current.imag:.3e}",
                f"{r.finite_current.real:.12g}", f"{r.finite_current.imag:.12g}",
                f"{r.fraction_captured:.4f}", f"{r.finite_phase_deg:.4f}", f"{r.relative_error:.6f}", r.converged,
            ])
    return path


def make_cim_figures(out_dir: Path) -> list[Path]:
    from electrojet_cim.plotting import (
        plot_2d_ionospheric_current_and_electric_field,
        plot_ground_current_pattern,
        plot_ionospheric_current_pattern,
        plot_validation_profiles,
    )

    print("WARNING: electrojet_cim fields are a placeholder (identical 'exact' and 'CIM' paths, ad-hoc image "
          "factor); these figures are layout previews, not physical results.")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_ground_current_pattern(str(out_dir / "ground_current_pattern.png")),
        plot_ionospheric_current_pattern(str(out_dir / "ionospheric_current_pattern.png")),
        plot_2d_ionospheric_current_and_electric_field(str(out_dir / "ionospheric_electric_field.png")),
    ]
    paths.extend(plot_validation_profiles(str(out_dir)))
    return [Path(p) for p in paths]


def copy_to_docs(paths: list[Path], dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for p in paths:
        if p.suffix == ".png" and p.exists():
            copied.append(Path(shutil.copy2(p, dest / p.name)))
    return copied


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the return-current figures and tables.")
    parser.add_argument("--periods", type=float, nargs="+", default=list(_PLOTTING["default_periods"]),
                        help="source periods in seconds (default: %(default)s)")
    parser.add_argument("--zmax", type=float, default=float(_PLOTTING["default_zmax_m"]),
                        help="depth of the finite domain in metres (default: %(default)s). Skin depths grow "
                             "as sqrt(T): scale this with the period for long-period sweeps.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / _PLOTTING["output_dir"])
    parser.add_argument("--include-e-diagnostics", action="store_true",
                        help="also write the E(z) figures (internal diagnostics, not for the paper)")
    parser.add_argument("--skip-cim", action="store_true", help="skip the finite-electrojet (CIM) figures")
    parser.add_argument("--docs", action="store_true",
                        help=f"copy paper-facing return-current PNGs into {DOCS_FIGURES}")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cases = all_cases()
    out_dir: Path = args.output_dir

    figures = build_all_figures(cases, args.periods, args.zmax, str(out_dir), args.include_e_diagnostics)
    for path in figures:
        print(f"saved {path} (+ .pdf)")

    for T in args.periods:
        rows = total_current_summary(cases, T, args.zmax)
        csv_path = write_capture_csv(rows, out_dir / _PLOTTING["filenames"]["capture_summary"].format(tag=_period_tag(T)))
        print(f"saved {csv_path}")
        for r in rows:
            flag = "" if r.converged else "   <-- not converged: increase zmax for this period"
            print(f"  T={r.T:g}s case={r.case} I_fin={r.finite_current:.4f} capture={r.fraction_captured:.2f}% "
                  f"phase={r.finite_phase_deg:+.2f} deg rel.err={r.relative_error:.3f}{flag}")

    captions = out_dir / _PLOTTING["filenames"]["captions"]
    captions.write_text(figure_captions(cases, args.periods, args.zmax))
    print(f"saved {captions}")

    cim_figures: list[Path] = []
    if not args.skip_cim:
        cim_figures = make_cim_figures(out_dir.parent / "electrojet_cim")
        for path in cim_figures:
            print(f"saved {path}")

    if args.docs:
        paper_pngs = [p for p in figures if "diagnostics" not in p.parts]
        for p in copy_to_docs(paper_pngs, DOCS_FIGURES):
            print(f"copied {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
