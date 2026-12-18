from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import electrojet_cim
from electrojet_cim import plotting
from electrojet_cim.fields import field_from_exact_U_current, field_from_U_current
from electrojet_cim.geometry import image_depth_horizontal, image_depth_vertical, surface_impedance
from electrojet_cim.plotting import (
    DEFAULT_LAYERS,
    DEFAULT_PARAMS,
    plot_2d_ionospheric_and_ground_current,
    plot_2d_ionospheric_current_and_electric_field,
    plot_circular_ionospheric_and_ground_current,
    plot_ground_current_pattern,
    plot_ionospheric_current_pattern,
    plot_return_current_profile,
    plot_uniform_earth_helix_3d,
    plot_validation_profiles,
)
from return_current.style import check_print_legibility

ARGS = (DEFAULT_PARAMS["I0"], DEFAULT_PARAMS["L"], DEFAULT_PARAMS["h"], DEFAULT_PARAMS["T"], DEFAULT_LAYERS)


def test_public_exports_are_present() -> None:
    for name in ("field_from_U_current", "field_from_exact_U_current", "surface_impedance", "u_current_solution"):
        assert name in electrojet_cim.__all__
    assert electrojet_cim.plot_validation_profiles is plot_validation_profiles  # lazy plotting export


def test_geometry_helpers_are_consistent() -> None:
    T = 300.0
    Z = surface_impedance(DEFAULT_LAYERS, T)
    p_h = image_depth_horizontal(Z, T)
    p_v = image_depth_vertical(Z, T, horizontal_wavenumber=0.0)
    np.testing.assert_allclose(p_v, p_h)
    assert np.isfinite(p_h)


def test_field_functions_handle_vector_inputs() -> None:
    x = np.array([-250e3, 0.0, 250e3])
    y = np.array([100e3, 100e3, 500e3])
    B_cim, E_cim = field_from_U_current(*ARGS, x, y)
    B_ex, E_ex = field_from_exact_U_current(*ARGS, x, y, np.array([0.0, 10e3, 60e3]))
    assert B_cim.shape == B_ex.shape == (3, 3)
    assert E_cim.shape == E_ex.shape == (2, 3)
    assert np.all(np.isfinite(B_ex)) and np.all(np.isfinite(E_ex))
    assert np.all(np.isfinite(B_cim)) and np.all(np.isfinite(E_cim))


def test_cim_refuses_depths_below_the_surface() -> None:
    with pytest.raises(ValueError, match="surface"):
        field_from_U_current(*ARGS, 0.0, 0.0, 10e3)


def test_exact_field_decays_with_depth_in_the_earth() -> None:
    _, e0 = field_from_exact_U_current(*ARGS, 0.0, 0.0, 0.0)
    _, e60 = field_from_exact_U_current(*ARGS, 0.0, 0.0, 60e3)
    assert np.abs(e60[1]) < np.abs(e0[1])


# Every electrojet figure function, called the way the scripts call it.
FIGURE_CALLS = {
    "ground_current_pattern": lambda d: plot_ground_current_pattern(str(d / "fig.png")),
    "return_current_profile": lambda d: plot_return_current_profile(str(d / "fig.png")),
    "ionospheric_current_pattern": lambda d: plot_ionospheric_current_pattern(str(d / "fig.png")),
    "circular_ionospheric_ground_current": lambda d: plot_circular_ionospheric_and_ground_current(str(d / "fig.png")),
    "ionospheric_2d_ground_current": lambda d: plot_2d_ionospheric_and_ground_current(str(d / "fig.png")),
    "ionospheric_electric_field": lambda d: plot_2d_ionospheric_current_and_electric_field(str(d / "fig.png")),
    "uniform_earth_helix_3d": lambda d: plot_uniform_earth_helix_3d(str(d / "fig.png")),
    "pv1998_profiles": lambda d: plot_validation_profiles(str(d)),
}


@pytest.mark.parametrize("name", sorted(FIGURE_CALLS))
def test_figures_are_legible_in_print(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each figure is at most double-column width, has no text below the
    minimum print size, and is written as both PNG and vector PDF."""
    real_save = plotting.save_figure
    problems: list[str] = []
    saved: list[Path] = []

    def checked_save(fig, path_stem, *args, **kwargs):
        fig.canvas.draw()  # create tick labels and other lazily drawn text
        problems.extend(f"{Path(path_stem).name}: {p}" for p in check_print_legibility(fig))
        written = real_save(fig, path_stem, *args, **kwargs)
        saved.extend(written)
        return written

    monkeypatch.setattr(plotting, "save_figure", checked_save)
    result = FIGURE_CALLS[name](tmp_path)

    returned = result if isinstance(result, list) else [result]
    assert saved, "figure was not saved through save_figure"
    assert problems == []
    for png in returned:
        assert png.suffix == ".png" and png.exists() and png.stat().st_size > 0
        assert png.with_suffix(".pdf").exists()


def test_current_direction_symbols_follow_the_right_hand_rule() -> None:
    """PV98 axes: x north, y east, z down (right-handed). Out of the page is
    right x up. Map view (east right, north up): up out of the page, so the
    downward field-aligned current at the west end is a circled cross and the
    upward one at the east end a circled dot. North-depth section (north
    right, depth down): east out of the page, so the eastward electrojet is a
    circled dot."""
    north, east, down = np.eye(3)
    assert np.allclose(np.cross(north, east), down)  # right-handed
    out_map = np.cross(east, north)
    assert np.dot(down, out_map) < 0 and np.dot(-down, out_map) > 0
    out_section = np.cross(north, -down)
    assert np.allclose(out_section, east)


def test_u_current_marks_direction_and_field_aligned_currents() -> None:
    import matplotlib.pyplot as plt
    from matplotlib.text import Annotation

    from electrojet_cim.plotting import _draw_u_current

    fig, ax = plt.subplots()
    try:
        _draw_u_current(ax, 1000.0)
        arrows = [c for c in ax.get_children() if isinstance(c, Annotation)]
        assert len(arrows) == 1
        (x_tip, _), (x_tail, _) = arrows[0].xy, arrows[0].xyann
        assert x_tip > x_tail  # eastward, along I0
        markers = [(ln.get_marker(), float(ln.get_xdata()[0])) for ln in ax.get_lines() if ln.get_marker() != "None"]
        assert ("x", -500.0) in markers  # into the page (down) at the west end
        assert ("o", 500.0) in markers and sum(m == ("o", 500.0) for m in markers) == 2  # circled dot at the east end
    finally:
        plt.close(fig)
