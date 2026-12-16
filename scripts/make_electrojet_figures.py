"""Electrojet (PV98 U-current) figures: validation profiles, ground current, return current.

Writes to outputs/electrojet_cim/. With --docs, also copies the figures cited
in docs/03_electrojet_cim_status.md to docs/figures/ (prefixed ``ej_``).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from electrojet_cim.plotting import (  # noqa: E402
    plot_ground_current_pattern,
    plot_return_current_profile,
    plot_validation_profiles,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "electrojet_cim")
    parser.add_argument("--docs", action="store_true", help="copy the cited PNGs to docs/figures/")
    args = parser.parse_args(argv)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    written = list(plot_validation_profiles(str(out_dir)))
    written.append(plot_ground_current_pattern(str(out_dir / "ground_current_pattern.png")))
    written.append(plot_return_current_profile(str(out_dir / "return_current_profile.png")))
    for path in written:
        print(path)

    if args.docs:
        docs_fig = PROJECT_ROOT / "docs" / "figures"
        docs_fig.mkdir(parents=True, exist_ok=True)
        for path in written:
            target = docs_fig / f"ej_{Path(path).name}"
            shutil.copy2(path, target)
            print("docs:", target.relative_to(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
