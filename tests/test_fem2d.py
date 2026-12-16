"""2-D E-polarization finite elements (induction_fem.fem2d) for a line current
over layered and coastal earths, against the exact wavenumber integral and
the complex-image method (induction_fem.reference)."""
from __future__ import annotations

import numpy as np
import pytest

from induction_fem.fem2d import CoastModel, LayeredModel, MeshSpec, build_mesh, solve_line_current
from induction_fem.reference import (
    MU0,
    LayeredEarth,
    LineSource,
    cim_return_fraction,
    cim_sheet_current,
    cim_surface_fields,
    image_depth,
    line_source_surface_fields,
    pv98_earth,
    return_fraction,
    sheet_current,
    total_earth_current,
)
from return_current.cases import get_case

T = 300.0
SRC = LineSource(h=110e3, I=1e6)
COARSE = MeshSpec(R=1e7, h_prof=20e3)  # ~20k unknowns, ~0.1 s per solve


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.fixture(scope="module")
def pv98_solution():
    return solve_line_current(LayeredModel(pv98_earth()), T, SRC, COARSE)


# ------------------------------------------------------------ reference checks
def test_exact_reference_direct_and_cim_subtracted_agree() -> None:
    y = np.linspace(-1000e3, 1000e3, 101)
    a = line_source_surface_fields(y, T, pv98_earth(), SRC, subtract_cim=True)
    b = line_source_surface_fields(y, T, pv98_earth(), SRC, subtract_cim=False)
    for key in ("E", "By", "Bz"):
        assert _rel(a[key], b[key]) < 1e-9


def test_reference_faraday_and_sign_conventions() -> None:
    """dE_x/dy = i w B_z; the field under a +x current points in -y; the
    induced E opposes the source (E = -i w A with A parallel to I)."""
    omega = 2 * np.pi / T
    y = np.linspace(-400e3, 400e3, 8001)
    f = line_source_surface_fields(y, T, pv98_earth(), SRC)
    dEdy = np.gradient(f["E"], y)
    assert _rel(dEdy[100:-100] / (1j * omega), f["Bz"][100:-100]) < 1e-4
    mid = y.size // 2
    assert f["By"][mid].real < 0
    assert f["E"][mid].imag < 0


def test_perfect_conductor_and_insulator_limits() -> None:
    """rho -> 0: E -> 0 and B_y doubles; rho -> inf: B_y is the primary field."""
    y = np.linspace(-500e3, 500e3, 51)
    primary = -MU0 * SRC.I * SRC.h / (2 * np.pi * (y**2 + SRC.h**2))
    pec = line_source_surface_fields(y, T, LayeredEarth((1e-8,)), SRC)
    assert _rel(pec["By"], 2 * primary) < 1e-4
    assert np.max(np.abs(pec["E"])) < 1e-4 * np.max(np.abs(line_source_surface_fields(y, T, pv98_earth(), SRC)["E"]))
    ins = line_source_surface_fields(y, T, LayeredEarth((1e9,)), SRC)
    assert _rel(ins["By"], primary) < 1e-3
    assert _rel(cim_surface_fields(y, T, 0.0, SRC)["By"], 2 * primary) < 1e-12


def test_exact_total_earth_current_is_minus_I() -> None:
    for earth in (pv98_earth(), LayeredEarth.from_case(get_case("A")), LayeredEarth.from_case(get_case("B"))):
        for period in (300.0, 3600.0):
            assert abs(total_earth_current(period, earth, SRC) / (-SRC.I) - 1.0) < 1e-9


# ----------------------------------------------------------------- FEM vs exact
@pytest.mark.parametrize(
    "earth",
    [LayeredEarth.from_case(get_case(n)) for n in "ABC"] + [pv98_earth()],
    ids=["A", "B", "C", "PV98"],
)
def test_fem2d_surface_fields_match_exact(earth: LayeredEarth) -> None:
    sol = solve_line_current(LayeredModel(earth), T, SRC, COARSE)
    m = np.abs(sol.y) <= 1000e3
    ex = line_source_surface_fields(sol.y[m], T, earth, SRC)
    assert _rel(sol.surface_E()[m], ex["E"]) < 5e-3
    assert _rel(sol.surface_By()[m], ex["By"]) < 5e-3
    assert _rel(sol.surface_Bz()[m], ex["Bz"]) < 2e-2


def test_cim_accuracy_depends_on_the_earth() -> None:
    """CIM is within ~1-3 % of the exact fields for PV98 but fails for a thin
    conductor over a resistor (Case A), where C(k) varies over k ~ 1/h."""
    y = np.linspace(-1000e3, 1000e3, 201)
    errs = {}
    for name, earth in [("PV98", pv98_earth()), ("A", LayeredEarth.from_case(get_case("A")))]:
        ex = line_source_surface_fields(y, T, earth, SRC)
        cim = cim_surface_fields(y, T, image_depth(T, earth), SRC)
        errs[name] = _rel(cim["E"], ex["E"])
    assert errs["PV98"] < 0.02
    assert errs["A"] > 0.05


def test_mesh_has_lines_at_source_surface_interfaces_and_coast() -> None:
    model = CoastModel(pv98_earth())
    src = LineSource(y0=-300e3)
    y, z = build_mesh(model, T, src, COARSE)
    for zz in [0.0, -src.h, 4e3, 20e3, 50e3]:
        assert np.any(z == zz)
    for yy in [0.0, -300e3]:
        assert np.any(y == yy)


# -------------------------------------------------------------- return current
def test_total_earth_current_tends_to_minus_I_as_box_grows() -> None:
    """The box walls (E = 0: perfect conductors) carry what the earth misses.
    The deficit falls as 1/R: 1 - I_earth/(-I) ~ 1.18 (h + p) / R."""
    earth = pv98_earth()
    p = image_depth(T, earth)
    deficits = []
    for R in (1e6, 1e7, 1e8):
        sol = solve_line_current(LayeredModel(earth), T, SRC, MeshSpec(R=R, h_prof=40e3))
        deficits.append(1.0 - sol.total_earth_current() / (-SRC.I))
    deficits = np.array(deficits)
    assert np.all(np.diff(np.abs(deficits)) < 0)
    assert abs(deficits[-1]) < 3e-3
    coeff = deficits[-1] * 1e8 / (SRC.h + p)
    assert abs(coeff - 1.18) < 0.03


def test_return_current_distribution_and_centroid(pv98_solution) -> None:
    sol = pv98_solution
    earth = pv98_earth()
    p = image_depth(T, earth)
    yc, K = sol.sheet_current()
    m = np.abs(yc) < 1000e3
    Kex = sheet_current(yc[m], T, earth, SRC)
    assert _rel(K[m], Kex) < 2e-3
    assert _rel(cim_sheet_current(yc[m], p, SRC), Kex) < 0.06  # CIM's perfect-conductor sheet at depth p
    Y = np.array([110e3, 500e3, 1000e3])
    assert np.max(np.abs(sol.return_fraction(Y) - return_fraction(Y, T, earth, SRC))) < 2e-3
    assert np.max(np.abs(cim_return_fraction(Y, p, SRC) - return_fraction(Y, T, earth, SRC))) < 0.02
    # depth centroid of the laterally integrated current is exactly p (k = 0 Ampere)
    assert abs(sol.depth_centroid() - p) < 5e-3 * abs(p)


def test_coast_keeps_total_and_pulls_return_current_into_the_ocean() -> None:
    model = CoastModel(pv98_earth())
    frac = {}
    for ys in (-300e3, 300e3):
        src = LineSource(y0=ys)
        sol = solve_line_current(model, T, src, COARSE)
        total = sol.total_earth_current() / (-src.I)
        assert abs(total - 1.0) < 0.03  # box deficit ~1.2 (h+p)/R
        ocean = sol.total_earth_current(sol.element_mask(model.ocean_mask)) / sol.total_earth_current()
        frac[ys] = ocean.real
    assert frac[-300e3] > 0.85  # electrojet offshore: ~90 % returns in the ocean
    assert 0.1 < frac[300e3] < 0.3  # 300 km inland: ~20 % still returns in the ocean


def test_coast_mesh_refinement_changes_little() -> None:
    model = CoastModel(pv98_earth())
    src = LineSource(y0=0.0)
    spec = MeshSpec(R=1e7, h_prof=40e3)
    out = []
    for r in (0, 1):
        spec.refine = r
        sol = solve_line_current(model, T, src, spec)
        out.append((sol.total_earth_current(sol.element_mask(model.ocean_mask)), sol.surface_E()))
    assert abs(out[1][0] - out[0][0]) < 5e-3 * abs(out[1][0])
    # nested meshes: refined nodal values at the coarse nodes
    assert _rel(out[0][1], out[1][1][::2]) < 1e-2
