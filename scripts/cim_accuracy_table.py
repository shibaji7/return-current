"""How good is the CIM? The table in docs/03 §3.4, printed as markdown.

For each earth and period: the largest deviation of the CIM from the exact
layered-earth solution along x at y = 100 km and y = 500 km, as a % of the
largest exact value on that profile, for B and for E. PV98's source: I0 = 1 MA,
L = 1000 km, h = 110 km. The same measure as ``cim_vs_exact`` in
``tests/test_equivalence.py``.

    python scripts/cim_accuracy_table.py
"""
from __future__ import annotations

import numpy as np

from electrojet_cim.cim import cim_surface_fields
from electrojet_cim.fields import u_current_solution
from electrojet_cim.geometry import image_depth_horizontal, surface_impedance
from electrojet_cim.spectral import SpectralGrid

I0, L, H = 1.0e6, 1.0e6, 110.0e3
PERIODS = (60.0, 300.0, 3600.0)
GRID = SpectralGrid(n=1024, dx=20e3)
X = np.linspace(-1000e3, 1000e3, 81)
PROFILES_Y = (100e3, 500e3)
EARTHS = {
    "PV98 three-layer": [(100.0, 20e3), (2000.0, 30e3), (50.0, np.inf)],
    "Uniform 100 Ω m": [(100.0, np.inf)],
    "Uniform 1000 Ω m": [(1000.0, np.inf)],
    "Québec five-layer (Boteler & Pirjola 1998)": [
        (20000.0, 15e3), (200.0, 10e3), (1000.0, 125e3), (100.0, 200e3), (3.0, np.inf),
    ],
    "Case B (3000 over 10 Ω m)": [(3000.0, 100e3), (10.0, np.inf)],
    "Case A (10 Ω m, 10 km over 3000 Ω m)": [(10.0, 10e3), (3000.0, np.inf)],
}


def worst_deviation(layers, period: float) -> tuple[float, float]:
    """Largest |CIM - exact| over both profiles, as a fraction of each profile's peak, for B and E."""
    p = image_depth_horizontal(surface_impedance(layers, period), period)
    sol = u_current_solution(I0, L, H, period, layers, grid=GRID)
    worst_b = worst_e = 0.0
    for y in PROFILES_Y:
        b_cim, e_cim = cim_surface_fields(I0, L, H, p, 2.0 * np.pi / period, X, y)
        b_ex, e_ex = sol.at_points(X, y)
        worst_b = max(worst_b, float(np.max(np.abs(b_cim - b_ex)) / np.max(np.abs(b_ex))))
        worst_e = max(worst_e, float(np.max(np.abs(e_cim - e_ex)) / np.max(np.abs(e_ex))))
    return worst_b, worst_e


def main() -> None:
    print("| Earth | " + " | ".join(f"{T:.0f} s" for T in PERIODS) + " |")
    print("|---|" + "---|" * len(PERIODS))
    for name, layers in EARTHS.items():
        cells = [f"{100 * b:.1f} / {100 * e:.1f}" for b, e in (worst_deviation(layers, T) for T in PERIODS)]
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
