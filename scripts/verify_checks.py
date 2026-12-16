"""
Standalone verification script -- NOT pytest, just plain print() and asserts
with try/except so it always prints something regardless of terminal/harness
stdout-capturing quirks.

Run from the repository root with:

    python scripts/verify_checks.py
"""
from pathlib import Path
import sys

import numpy as np


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def check(name, condition, detail="", results=None):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}  {detail}", flush=True)
    if results is not None:
        results.append((name, condition))


def main() -> int:
    print("=== verify_checks.py starting ===", flush=True)

    try:
        from return_current.cases import CASE_A, CASE_B, CASE_C
        from return_current.currents import (
            cumulative_integral,
            current_density,
            layer_current_breakdown,
            total_current_finite,
            total_current_infinite,
        )
        from return_current.earth_model import two_layer_fields, layer_params
        print("Imports OK", flush=True)
    except Exception as e:
        print(f"IMPORT FAILED: {type(e).__name__}: {e}", flush=True)
        return 1

    results = []

    print("\n--- Test 1: exact invariance (Ampere's law), 5 random draws ---", flush=True)
    rng = np.random.default_rng(1234)
    for i in range(5):
        rho1 = 10 ** rng.uniform(0, 4)
        rho2 = 10 ** rng.uniform(0, 4)
        d = 10 ** rng.uniform(2, 6)
        T = 10 ** rng.uniform(1, 4)
        I_total = total_current_infinite(rho1, rho2, d, T)
        err = abs(I_total - 1.0)
        check(
            f"invariance draw {i}",
            err < 1e-8,
            f"rho1={rho1:.4g} rho2={rho2:.4g} d={d:.4g} T={T:.4g} -> I_total={I_total:.10f} err={err:.2e}",
            results,
        )

    print("\n--- Test 2: exact 45 degree surface phase (uniform case) ---", flush=True)
    for rho, T, d in [(100.0, 300.0, 10_000.0), (5.0, 3600.0, 1_234.0), (1.0, 60.0, 1.0)]:
        fields = two_layer_fields(rho, rho, d, T, H0=1.0 + 0j)
        phase = np.degrees(np.angle(fields.E1(0.0)))
        diff = abs(phase - 45.0)
        check(f"45deg rho={rho} T={T} d={d}", diff < 1e-6, f"phase={phase:.10f} deg  diff={diff:.2e}", results)

    print("\n--- Test 3: layer breakdown matches reference values ---", flush=True)
    ref = {
        "A": (10.0, 3000.0, 10_000.0, 0.925304 + 0.071342j, 0.074696 - 0.071342j),
        "B": (3000.0, 10.0, 100_000.0, 0.014495 + 0.054684j, 0.985505 - 0.054684j),
        "C": (100.0, 100.0, 10_000.0, 0.114240 + 0.102058j, 0.885760 - 0.102058j),
    }
    for name, (rho1, rho2, d, exp_I1, exp_I2) in ref.items():
        I1, I2 = layer_current_breakdown(rho1, rho2, d, 300.0, H0=1.0 + 0j)
        err1, err2 = abs(I1 - exp_I1), abs(I2 - exp_I2)
        check(
            f"breakdown Case {name}",
            err1 < 1e-5 and err2 < 1e-5,
            f"I1={I1:.6f} (exp {exp_I1:.6f}, err {err1:.2e})  I2={I2:.6f} (exp {exp_I2:.6f}, err {err2:.2e})",
            results,
        )

    print("\n--- Test 4: regression capture % at T=300s, zmax=300km ---", flush=True)
    expected_capture = {"A": 99.0, "B": 100.0, "C": 103.1}
    for case in [CASE_A, CASE_B, CASE_C]:
        I_fin = total_current_finite(case.rho1, case.rho2, case.d, 300.0, 300_000.0)
        I_inf = total_current_infinite(case.rho1, case.rho2, case.d, 300.0)
        capture = abs(I_fin) / abs(I_inf) * 100.0
        diff = abs(capture - expected_capture[case.name])
        check(
            f"capture Case {case.name}",
            diff < 1.0,
            f"capture={capture:.2f}% expected~{expected_capture[case.name]}%",
            results,
        )

    print("\n=== SUMMARY ===", flush=True)
    n_pass = sum(1 for _, ok in results if ok)
    n_total = len(results)
    print(f"{n_pass}/{n_total} checks passed", flush=True)
    for name, ok in results:
        if not ok:
            print(f"  FAILED: {name}", flush=True)

    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
