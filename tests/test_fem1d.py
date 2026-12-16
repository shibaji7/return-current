"""1-D TE finite elements (induction_fem.fem1d) against the plane-wave package
(k = 0) and the layered C-response recursion (k > 0)."""
from __future__ import annotations

import numpy as np
import pytest

from induction_fem.fem1d import layered_mesh, observed_orders, refine, solve_te1d
from induction_fem.reference import (
    MU0,
    LayeredEarth,
    c_response,
    gamma,
    image_depth,
    layer_currents,
    layered_profile,
    pv98_earth,
)
from return_current.cases import get_case
from return_current.currents import ampere_cumulative_current
from return_current.earth_model import mu0 as rc_mu0
from return_current.earth_model import two_layer_fields

PERIODS = [300.0, 3600.0]


def test_mu0_is_the_shared_constant() -> None:
    assert MU0 == rc_mu0


# ------------------------------------------------------------ analytic reference
@pytest.mark.parametrize("T", PERIODS)
@pytest.mark.parametrize("name", ["A", "B", "C"])
def test_reference_recursion_matches_plane_wave_package(name: str, T: float) -> None:
    """C(0), the k = 0 depth profile and the layer currents of the recursion
    reproduce return_current's two-layer closed forms."""
    case = get_case(name)
    earth = LayeredEarth.from_case(case)
    f = two_layer_fields(case.rho1, case.rho2, case.d, T)
    p_rc = f.E1(0.0) / (1j * f.omega * MU0)
    assert abs(image_depth(T, earth) - p_rc) <= 1e-12 * abs(p_rc)
    z = np.linspace(0.0, 400e3, 801)
    E, _ = layered_profile(0.0, T, earth, z)
    Eref = f.E(z, z < case.d)
    assert np.max(np.abs(E - Eref)) <= 1e-12 * np.max(np.abs(Eref))
    K = layer_currents(0.0, T, earth, -1j * f.omega * MU0)[:, 0]
    assert abs(K.sum() - 1.0) < 1e-12  # Ampere: total = H0


def test_c_response_limits_and_stability() -> None:
    T = 300.0
    omega = 2 * np.pi / T
    uniform = LayeredEarth((100.0,))
    k = np.array([0.0, 1e-6, 1e-4])
    assert np.allclose(c_response(k, T, uniform), 1.0 / gamma(k, omega, 0.01), rtol=1e-14)
    # large k: the earth looks like an insulator to the source, C -> 1/k
    assert abs(c_response(1e-2, T, pv98_earth()) * 1e-2 - 1.0) < 1e-5  # kC - 1 ~ i w mu0 sigma / 2k^2
    # a top layer thousands of skin depths thick must not overflow
    thick = LayeredEarth((0.01, 1000.0), (1e6,))
    C = c_response(np.array([0.0, 1e-5]), 1.0, thick)
    assert np.all(np.isfinite(C))
    assert np.allclose(C, 1.0 / gamma(np.array([0.0, 1e-5]), 2 * np.pi, 100.0), rtol=1e-12)


def test_pv98_image_depth() -> None:
    """Pirjola & Viljanen (1998): p = 57 - 42i km at T = 300 s."""
    p = image_depth(300.0, pv98_earth()) / 1e3
    assert abs(p - (57 - 42j)) < 0.5
    fem = solve_te1d(pv98_earth(), 300.0, degree=2).p / 1e3
    assert abs(fem - p) < 1e-3


# ------------------------------------------------------------------ k = 0 checks
@pytest.mark.parametrize("T", PERIODS)
@pytest.mark.parametrize("name", ["A", "B", "C"])
def test_fem1d_plane_wave_matches_return_current(name: str, T: float) -> None:
    """E, J (both sides of the interface), running current, total current and
    image depth against the closed-form two-layer solution."""
    case = get_case(name)
    earth = LayeredEarth.from_case(case)
    sol = solve_te1d(earth, T, degree=2)  # default mesh: 14-16 elements
    f = two_layer_fields(case.rho1, case.rho2, case.d, T)
    v = sol.vertices
    in1 = v <= case.d
    Eref = f.E(v, in1)
    assert np.max(np.abs(sol.E_at(v) - Eref)) < 1e-5 * np.max(np.abs(Eref))
    # running integral of J against Ampere's H0 - H(z)
    assert np.max(np.abs(sol.cumulative_current() - ampere_cumulative_current(f, v, in1))) < 1e-5
    # discrete Ampere: v = 1 is a test function, so the total is H0 to round-off
    assert abs(sol.total_current() - 1.0) < 1e-11
    # J jumps by rho1/rho2 at the interface; both one-sided values are right
    J_above = sol.J_at(case.d, side="above")[0]
    J_below = sol.J_at(case.d, side="below")[0]
    assert abs(J_above - f.E1(case.d) / case.rho1) < 1e-5 * abs(f.E1(case.d) / case.rho1)
    assert abs(J_below - f.E2(case.d) / case.rho2) < 1e-5 * abs(f.E2(case.d) / case.rho2)
    assert abs(J_above / J_below - case.rho2 / case.rho1) < 1e-9 * case.rho2 / case.rho1
    p = image_depth(T, earth)
    assert abs(sol.p - p) < 1e-5 * abs(p)
    assert abs(sol.centroid_depth() - p) < 1e-5 * abs(p)  # return_current doc 1.6
    H = sol.H_vertices()
    assert np.max(np.abs(H - f.H(v, in1))) < 1e-5


# ------------------------------------------------------------------ k > 0 checks
@pytest.mark.parametrize("k", [3e-6, 1e-5, 1e-4])
@pytest.mark.parametrize("earth", [pv98_earth(), LayeredEarth.from_case(get_case("A"))], ids=["PV98", "A"])
def test_fem1d_wavenumber_response_matches_recursion(earth: LayeredEarth, k: float) -> None:
    sol = solve_te1d(earth, 300.0, k=k, degree=2)
    C = c_response(k, 300.0, earth)
    assert abs(sol.C - C) < 1e-5 * abs(C)
    E, _ = layered_profile(k, 300.0, earth, sol.vertices)
    assert np.max(np.abs(sol.E_at(sol.vertices) - E)) < 1e-5 * np.max(np.abs(E))


@pytest.mark.parametrize("k", [0.0, 1.0 / 110e3])
def test_fem1d_convergence_orders(k: float) -> None:
    """Nested refinement: C(k) converges at order 2 (P1) and 4 (P2)."""
    earth = pv98_earth()
    C = c_response(k, 300.0, earth)
    base = layered_mesh(earth, 300.0, k, elems_per_decay=2)
    for degree, expected in [(1, 2.0), (2, 4.0)]:
        h, err = [], []
        for r in range(4):
            v = refine(base, r)
            h.append(np.max(np.diff(v)))
            err.append(abs(solve_te1d(earth, 300.0, k=k, degree=degree, vertices=v).C - C) / abs(C))
        orders = observed_orders(np.array(h), np.array(err))
        assert np.all(np.abs(orders - expected) < 0.15), (degree, orders)


def test_mesh_has_vertices_on_interfaces() -> None:
    earth = pv98_earth()
    v = layered_mesh(earth, 300.0)
    for zi in earth.interfaces:
        assert np.any(v == zi)
    with pytest.raises(ValueError):
        solve_te1d(earth, 300.0, vertices=np.linspace(0.0, 100e3, 7))  # misses 20 km
