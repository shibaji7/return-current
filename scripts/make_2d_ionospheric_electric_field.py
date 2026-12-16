from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from electrojet_cim.plotting import plot_2d_ionospheric_current_and_electric_field


def main() -> int:
    out_dir = PROJECT_ROOT / "outputs" / "electrojet_cim"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ionospheric_electric_field.png"
    print(plot_2d_ionospheric_current_and_electric_field(str(out_path)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
