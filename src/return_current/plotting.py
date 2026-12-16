"""Journal-ready figures for the two-layer return-current model.

Paper-facing figures (current density J only, per D. Boteler, 2026-07-08):

* ``abs_phase_<T>``           |J(z)| and arg J(z) versus depth
* ``cumulative_J_re_im_<T>``  running integrals of Re J and Im J
* ``helical_J_3d_<T>``        complex phasor of J versus depth
* ``capture_convergence``     error of the finite-domain total vs domain depth

The E(z) versions (``field="E"``) are kept as internal diagnostics and are
written to a ``diagnostics/`` sub-folder only on request.

Every ``*_figure`` function returns a matplotlib Figure drawn at its final
print size; the matching ``plot_*`` function saves it as PNG + PDF via
:func:`return_current.style.save_figure` and returns the PNG path.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .cases import EarthCase
from .config import plotting_config
from .currents import (
    CONVERGENCE_TOLERANCE,
    cumulative_integral,
    current_density,
    layered_depth_grid,
    total_current_finite,
    total_current_summary,
)
from .earth_model import two_layer_fields
from .style import FONTS, LINES, PALETTE, apply_style, case_style, figure_size, panel_label, reference_line_kwargs, save_figure

_PLOTTING = plotting_config()["plotting"]
_FIGURE = _PLOTTING["figure"]
_FILENAMES = _PLOTTING["filenames"]
_SURFACE_EPSILON = float(_PLOTTING["surface_epsilon_m"])

HELICAL_PHASOR_NOTE = (
    "Arrows: complex phasor of {field} (Re, Im) at each depth. The rotation is in the phase plane; "
    "the current itself stays horizontal and unidirectional at every depth."
)

HELICAL_J_CAPTION = (
    "Each arrow represents the complex phasor amplitude of the current density at a given depth, "
    "decomposed into real and imaginary parts. The apparent rotation with depth is a rotation in the "
    "complex-amplitude (phase) plane, not a physical rotation of the current's spatial direction: the "
    "current remains horizontal and unidirectional at every depth; only its phase lag relative to the "
    "surface driving field, and its magnitude, change with depth."
)


# --------------------------------------------------------------------- helpers
def _period_tag(T: float) -> str:
    return f"{int(T)}s" if float(T).is_integer() else f"{T:g}s"


def _source_label(T: float) -> str:
    return rf"Plane-wave source, $T$ = {T:g} s, $H_0$ = 1 A m$^{{-1}}$"


def _check_field(field: str) -> None:
    if field not in {"J", "E"}:
        raise ValueError("field must be 'J' or 'E'")


def _profile(case: EarthCase, T: float, zmax: float, field: str, z0: float = 0.0):
    """Depth grid, layer mask and complex profile of J or E for one case."""
    fields = two_layer_fields(case.rho1, case.rho2, case.d, T)
    z, in1 = layered_depth_grid(case.d, zmax, n=int(_PLOTTING["depth_points"]), z0=z0)
    if field == "J":
        values = current_density(fields, case.rho1, case.rho2, case.d, z, in1)
    else:
        values = fields.E(z, in1)
    return z, values


def _line_kwargs(case: EarthCase) -> dict:
    style = case_style(case.name)
    return {"color": style["color"], "linestyle": style["linestyle"], "label": case.legend_label}


def _depth_panels(n: int, height_mm: float) -> tuple[Figure, np.ndarray]:
    apply_style()
    fig, axes = plt.subplots(
        1, n, figsize=figure_size(_FIGURE["profile_width"], height_mm), sharey=True, layout="constrained"
    )
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.04)
    return fig, np.atleast_1d(axes)


def _finish_depth_axes(axes: np.ndarray, zmax: float) -> None:
    for i, ax in enumerate(axes):
        ax.set_ylim(zmax / 1000.0, 0.0)  # depth increases downward
        ax.yaxis.set_major_locator(MultipleLocator(50))
        ax.yaxis.set_minor_locator(MultipleLocator(10))
        panel_label(ax, "abcdefgh"[i])
    axes[0].set_ylabel("Depth (km)")


def _figure_legend(fig: Figure, axes: np.ndarray, T: float) -> None:
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=len(labels),
        title=_source_label(T),
        alignment="center",
    )


# ------------------------------------------------------ |J| and phase profiles
def abs_phase_figure(cases: list[EarthCase], T: float, zmax: float) -> Figure:
    """(a) |J(z)| on a log axis and (b) unwrapped arg J(z), versus depth."""
    fig, axes = _depth_panels(2, _FIGURE["profile_height_mm"])
    for case in cases:
        z, J = _profile(case, T, zmax, "J", z0=_SURFACE_EPSILON)
        axes[0].plot(np.abs(J), z / 1000.0, **_line_kwargs(case))
        axes[1].plot(np.degrees(np.unwrap(np.angle(J))), z / 1000.0, **_line_kwargs(case))

    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"$|J|$ (A m$^{-2}$)")
    axes[1].set_xlabel(r"Phase of $J$ relative to $H_0$ (°)")
    axes[1].axvline(0.0, **reference_line_kwargs())
    axes[1].xaxis.set_major_locator(MultipleLocator(90))
    axes[1].xaxis.set_minor_locator(MultipleLocator(30))
    _finish_depth_axes(axes, zmax)
    _figure_legend(fig, axes, T)
    return fig


def plot_abs_phase(cases: list[EarthCase], T: float, zmax: float, out_path: str) -> Path:
    return save_figure(abs_phase_figure(cases, T, zmax), out_path)[0]


# ------------------------------------------------ cumulative Re / Im integrals
def cumulative_re_im_figure(cases: list[EarthCase], T: float, zmax: float, field: str = "J") -> Figure:
    """Running depth integrals of (a) Re and (b) Im of J (or E, diagnostic).

    Curves use trapezoidal integration on a grid that resolves the layer
    interface exactly (:func:`~return_current.currents.layered_depth_grid`).
    For J the integral is normalised by H0 and tends to 1 + 0i (Ampere's law).
    """
    _check_field(field)
    fig, axes = _depth_panels(2, _FIGURE["profile_height_mm"])
    for case in cases:
        z, values = _profile(case, T, zmax, field)
        axes[0].plot(cumulative_integral(z, np.real(values)), z / 1000.0, **_line_kwargs(case))
        axes[1].plot(cumulative_integral(z, np.imag(values)), z / 1000.0, **_line_kwargs(case))

    ref = reference_line_kwargs()
    if field == "J":
        axes[0].axvline(1.0, **ref)
        axes[0].text(1.0, 0.995, r" $H_0$", transform=axes[0].get_xaxis_transform(), ha="left", va="top",
                     fontsize=FONTS["annotation_pt"], color=PALETTE["ink_secondary"])
        axes[1].axvline(0.0, **ref)
        axes[0].set_xlabel(r"$\int_0^z \mathrm{Re}\,J\,dz'\;/\;H_0$")
        axes[1].set_xlabel(r"$\int_0^z \mathrm{Im}\,J\,dz'\;/\;H_0$")
    else:
        for ax in axes:
            ax.axvline(0.0, **ref)
        axes[0].set_xlabel(r"$\int_0^z \mathrm{Re}\,E\,dz'$ (V)")
        axes[1].set_xlabel(r"$\int_0^z \mathrm{Im}\,E\,dz'$ (V)")
    _finish_depth_axes(axes, zmax)
    _figure_legend(fig, axes, T)
    return fig


def plot_cumulative_re_im(cases: list[EarthCase], T: float, zmax: float, out_path: str, field: str = "J") -> Path:
    return save_figure(cumulative_re_im_figure(cases, T, zmax, field), out_path)[0]


# ------------------------------------------------- complex phasor vs depth (3-D)
def _add_filled_3d_arrow(ax, z: float, dx: float, dy: float, color: str, head_length_frac: float,
                         head_width_frac: float, shaft_linewidth: float) -> None:
    """Arrow from the depth axis (0, 0, z) to (dx, dy, z) in a constant-depth plane."""
    length = float(np.hypot(dx, dy))
    if length <= 0.0:
        return
    ux, uy = dx / length, dy / length
    vx, vy = -uy, ux
    head_length = min(length * head_length_frac, length * 0.45)
    head_width = min(length * head_width_frac, length * 0.40)
    base_x, base_y = ux * (length - head_length), uy * (length - head_length)
    ax.plot([0.0, base_x], [0.0, base_y], [z, z], color=color, linewidth=shaft_linewidth,
            solid_capstyle="round", zorder=2)
    half = 0.5 * head_width
    head = Poly3DCollection(
        [[(dx, dy, z), (base_x + vx * half, base_y + vy * half, z), (base_x - vx * half, base_y - vy * half, z)]],
        facecolors=color, edgecolors=color, linewidths=0.0,
    )
    ax.add_collection3d(head)


def _arrow_depth_indices(z: np.ndarray, count: int) -> np.ndarray:
    """Indices of the grid points closest to ``count`` evenly spaced depths."""
    targets = np.linspace(z[0], z[-1], count)
    return np.unique(np.searchsorted(z, targets).clip(0, z.size - 1))


def helical_figure(cases: list[EarthCase], T: float, zmax: float, field: str = "J") -> Figure:
    """Complex phasor of J(z) (or E, diagnostic) drawn in the Re-Im plane at
    each depth, one 3-D panel per case. See :data:`HELICAL_J_CAPTION`."""
    _check_field(field)
    apply_style()
    fig = plt.figure(figsize=figure_size(_FIGURE["helical_width"], _FIGURE["helical_height_mm"]))
    unit = "A m$^{-2}$" if field == "J" else "V m$^{-1}$"
    shaft = float(_FIGURE["helical_arrow_shaft_pt"])
    n = len(cases)
    width = 1.0 / n

    for i, case in enumerate(cases):
        ax = fig.add_axes([i * width - 0.035, 0.13, width + 0.02, 0.74], projection="3d")
        ax.set_facecolor("none")  # do not hide the neighbouring panel's tick labels
        color = case_style(case.name)["color"]
        z, values = _profile(case, T, zmax, field)
        bound = float(np.max(np.abs(np.concatenate([values.real, values.imag])))) or 1.0
        exponent = int(np.floor(np.log10(bound)))
        scale = 10.0 ** (-exponent)
        x, y, zk = values.real * scale, values.imag * scale, z / 1000.0
        lim = bound * scale * 1.08

        ax.plot(x, y, zk, color=color, linewidth=LINES["data_pt"] * 0.8, alpha=0.75)
        ax.plot([0, 0], [0, 0], [0, zk[-1]], color=PALETTE["reference"], linewidth=LINES["reference_pt"])
        for idx in _arrow_depth_indices(z, int(_FIGURE["helical_samples"]))[:-1]:
            _add_filled_3d_arrow(ax, float(zk[idx]), float(x[idx]), float(y[idx]), color,
                                 _FIGURE["helical_arrow_head_length_frac"],
                                 _FIGURE["helical_arrow_head_width_frac"], shaft)

        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(zmax / 1000.0, 0.0)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=3, symmetric=True))
        ax.zaxis.set_major_locator(MultipleLocator(100))
        ax.set_xlabel(f"Re {field}", labelpad=-5)
        ax.set_ylabel(f"Im {field}", labelpad=-5)
        ax.set_zlabel("Depth (km)", labelpad=-4)
        ax.tick_params(axis="both", which="major", pad=-2)
        ax.tick_params(axis="z", pad=-0.5)
        for pane_axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane_axis.set_pane_color((1, 1, 1, 0))
            pane_axis._axinfo["grid"].update(color=PALETTE["grid"], linewidth=LINES["grid_pt"])
            pane_axis.line.set_linewidth(LINES["axes_pt"])
        ax.view_init(elev=20, azim=-58)
        ax.set_box_aspect((1, 1, 1.5), zoom=0.98)
        x_mid = (i + 0.5) * width - 0.02
        fig.text(x_mid, 0.905, f"({'abc'[i]}) Case {case.name}: {case.label.lower()}", ha="center", va="bottom",
                 fontsize=FONTS["label_pt"])
        fig.text(x_mid, 0.895, rf"{field} in units of $10^{{{exponent}}}$ {unit}", ha="center", va="top",
                 fontsize=FONTS["annotation_pt"], color=PALETTE["ink_secondary"])

    fig.text(0.5, 0.975, _source_label(T), ha="center", va="center", fontsize=FONTS["legend_pt"])
    fig.text(0.5, 0.025, HELICAL_PHASOR_NOTE.format(field=field), ha="center", va="center",
             fontsize=FONTS["annotation_pt"], color=PALETTE["ink_secondary"], wrap=True)
    return fig


def plot_helical_3d(cases: list[EarthCase], T: float, zmax: float, out_path: str, field: str = "J") -> Path:
    return save_figure(helical_figure(cases, T, zmax, field), out_path)[0]


# ------------------------------------------- finite-domain convergence vs depth
def convergence_figure(cases: list[EarthCase], periods: list[float], zmax_marker: float) -> Figure:
    """Complex relative error |I(0..zmax) - H0| / |H0| versus domain depth,
    one panel per period. Shows why a fixed domain depth cannot serve all
    periods (skin depths grow as sqrt(T)) and that |I|/|H0| alone hides phase
    error."""
    apply_style()
    fig, axes = plt.subplots(1, len(periods), figsize=figure_size("double", 72.0), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.04)
    axes = np.atleast_1d(axes)
    zmax = np.logspace(3, 7, 600)  # 1 km to 10,000 km
    for i, (ax, T) in enumerate(zip(axes, periods)):
        for case in cases:
            err = [abs(total_current_finite(case.rho1, case.rho2, case.d, T, zm) - 1.0) for zm in zmax]
            ax.plot(zmax / 1000.0, err, **_line_kwargs(case))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 2.0)
        ax.axvline(zmax_marker / 1000.0, **reference_line_kwargs())
        ax.axhline(CONVERGENCE_TOLERANCE, **reference_line_kwargs())
        ax.text(zmax_marker / 1000.0, 1.2e-6, f"{zmax_marker / 1000:g} km ", ha="right", va="bottom",
                fontsize=FONTS["annotation_pt"], color=PALETTE["ink_secondary"])
        ax.text(1.0, CONVERGENCE_TOLERANCE, f" {CONVERGENCE_TOLERANCE:.0%}", ha="left", va="bottom",
                fontsize=FONTS["annotation_pt"], color=PALETTE["ink_secondary"])
        ax.set_xlabel(r"Domain depth $z_{\max}$ (km)")
        ax.set_title(rf"$T$ = {T:g} s", loc="center")
        panel_label(ax, "abcdefgh"[i])
    axes[0].set_ylabel(r"$|I(0 \rightarrow z_{\max}) - H_0|\,/\,|H_0|$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels))
    return fig


def plot_convergence(cases: list[EarthCase], periods: list[float], zmax_marker: float, out_path: str) -> Path:
    return save_figure(convergence_figure(cases, periods, zmax_marker), out_path)[0]


# ----------------------------------------------------------- batch + captions
def build_all_figures(
    cases: list[EarthCase],
    periods: list[float],
    zmax: float,
    output_dir: str,
    include_diagnostics: bool = False,
) -> list[Path]:
    """Write the paper-facing J figures (PNG + PDF) for every period; with
    ``include_diagnostics`` also the E(z) figures into ``diagnostics/``.
    Returns the PNG paths."""
    out_dir = Path(output_dir)
    diag_dir = out_dir / _PLOTTING["diagnostics_subdir"]
    outputs: list[Path] = []
    for T in periods:
        tag = _period_tag(T)
        outputs.append(plot_abs_phase(cases, T, zmax, str(out_dir / _FILENAMES["abs_phase"].format(tag=tag))))
        outputs.append(plot_cumulative_re_im(cases, T, zmax, str(out_dir / _FILENAMES["cumulative_j"].format(tag=tag)), "J"))
        outputs.append(plot_helical_3d(cases, T, zmax, str(out_dir / _FILENAMES["helical_j"].format(tag=tag)), "J"))
        if include_diagnostics:
            outputs.append(plot_cumulative_re_im(cases, T, zmax, str(diag_dir / _FILENAMES["cumulative_e"].format(tag=tag)), "E"))
            outputs.append(plot_helical_3d(cases, T, zmax, str(diag_dir / _FILENAMES["helical_e"].format(tag=tag)), "E"))
    outputs.append(plot_convergence(cases, periods, zmax, str(out_dir / _FILENAMES["convergence"])))
    return outputs


def figure_captions(cases: list[EarthCase], periods: list[float], zmax: float) -> str:
    """Draft Markdown captions for the paper-facing figures, with the
    capture numbers filled in from the closed-form totals."""
    case_text = "; ".join(f"Case {c.name}, {c.label.lower()} ({c.parameter_label.replace('$', '')})" for c in cases)
    lines = ["# Draft figure captions", "", f"Earth models: {case_text}.", ""]
    for T in periods:
        tag = _period_tag(T)
        rows = total_current_summary(cases, T, zmax)
        capture = ", ".join(f"{r.case} {r.fraction_captured:.1f} % ({r.finite_phase_deg:+.1f}°)" for r in rows)
        lines += [
            f"## T = {T:g} s",
            "",
            f"**{_FILENAMES['abs_phase'].format(tag=tag)}.** Magnitude (a) and phase relative to the surface "
            f"field H0 (b) of the induced current density J(z) for a single-frequency plane-wave source "
            f"(T = {T:g} s, H0 = 1 A/m). J is discontinuous at the layer interface (J = E/rho with E continuous); "
            f"its phase is continuous and rotates steadily with depth.",
            "",
            f"**{_FILENAMES['cumulative_j'].format(tag=tag)}.** Running depth integrals of the real (a) and "
            f"imaginary (b) parts of J, normalised by H0. By Ampere's law the integral from the surface to "
            f"depth z equals H0 - H(z), so as z grows the real part tends to H0 and the imaginary part to zero: "
            f"the total induced current is in phase with H0 for every earth model, even though J at the surface "
            f"leads H0 (by exactly 45° in the uniform case). Within the {zmax / 1000:g} km domain the integral "
            f"reaches {capture} of the infinite-depth total (magnitude, phase error). Curves are trapezoidal "
            f"integrals; the totals are closed-form.",
            "",
            f"**{_FILENAMES['helical_j'].format(tag=tag)}.** Complex phasor of J(z) for Cases "
            f"{', '.join(c.name for c in cases)} (T = {T:g} s). {HELICAL_J_CAPTION}",
            "",
        ]
    lines += [
        "## All periods",
        "",
        f"**{_FILENAMES['convergence']}.** Complex relative error of the current integrated over a finite "
        f"domain, |I(0 -> zmax) - H0| / |H0|, versus domain depth zmax, at T = "
        f"{' and '.join(f'{T:g}' for T in periods)} s. The dashed vertical line marks the {zmax / 1000:g} km "
        f"domain used in the other figures; the horizontal line marks {CONVERGENCE_TOLERANCE:.0%}. The error "
        f"oscillates and decays on the scale of the deepest relevant skin depth, so the domain needed for a given "
        f"accuracy grows as sqrt(T).",
        "",
    ]
    return "\n".join(lines)
