"""Figures for the finite-electrojet module.

Every figure uses the shared journal style in :mod:`return_current.style`: it is
built at its printed width (84, 129 or 174 mm), saved as a 300-dpi PNG plus a
vector PDF, and carries only short panel headings and (a), (b) labels; the
descriptive text belongs in the paper's captions.

Physics: ground fields come from :mod:`electrojet_cim.spectral` (exact
quasi-static solution for a horizontal sheet current over a layered earth) or,
for the PV98 comparison, also from the complex image method
(:mod:`electrojet_cim.cim`). Earth currents are J = sigma(z) E, horizontal.

Map views follow geographic convention: east (y) to the right, north (x) up.
They show the magnitude as filled colour and the direction as unit-length
arrows. Plotted quantities are converted from SI to geophysical display units
(nT, mV km^-1, uA m^-2, A m^-1); a power of ten is added to the unit when the
values fall far outside the 0.01-1000 range.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

from return_current.style import FONTS, PALETTE, apply_style, case_style, figure_size, panel_label, save_figure

from .fields import (
    field_from_U_current,
    image_return_current_across_midplane,
    return_current_across_midplane,
    u_current_solution,
)
from .spectral import (
    SpectralGrid,
    conductivity_at,
    ring_current_spectrum,
    sampled_stream_function_spectrum,
    solve_sheet,
)

DEFAULT_LAYERS = [(100.0, 20_000.0), (2000.0, 30_000.0), (50.0, float("inf"))]
DEFAULT_PARAMS = dict(I0=1_000_000.0 + 0j, L=1_000_000.0, h=110_000.0, T=300.0)
FIGURE_GRID = SpectralGrid(n=1024, dx=20_000.0)

# Colour roles. Ionospheric source and ground response get different
# perceptually uniform maps so the two are never compared colour-for-colour.
SOURCE_CMAP = "cividis"
GROUND_CMAP = "viridis"
SOURCE_COLOR = case_style("B")["color"]  # vermillion: ionospheric source current
GROUND_COLOR = case_style("A")["color"]  # blue: induced ground current
# Sequential (one hue, light to dark) for an ordered parameter such as period,
# paired with distinct dashes so the order survives greyscale print.
PERIOD_STYLES = (
    dict(color="#6A9BD1", linestyle=(0, (1.2, 1.2))),
    dict(color="#2F68AE", linestyle=(0, (4, 1.5))),
    dict(color="#0B2F5C", linestyle="solid"),
)

# SI -> display factor and unit for each plotted quantity.
_DISPLAY_UNITS = {
    "B": (1e9, "nT"),
    "E": (1e6, "mV km$^{-1}$"),
    "J_ground": (1e6, "µA m$^{-2}$"),
    "J_sheet": (1.0, "A m$^{-1}$"),
    "K": (1.0, "A m$^{-1}$"),
}

EAST_LABEL = "East, y (km)"
NORTH_LABEL = "North, x (km)"


# ---------------------------------------------------------------------------
# Shared computations
# ---------------------------------------------------------------------------


def _region(sol, east_km: float, north_km: float, stride: int = 1):
    """Exact fields on the spectral grid, cut to |y| <= east_km, |x| <= north_km.

    Returns (Y, X, B, E) in metres / SI with arrays indexed [ix, iy] so that
    east is the horizontal and north the vertical map axis.
    """
    X, Y, B, E = sol.on_grid()  # indexed [iy, ix]
    ix = np.abs(X[0]) <= north_km * 1000.0 + 1.0
    iy = np.abs(Y[:, 0]) <= east_km * 1000.0 + 1.0
    sel = np.ix_(iy, ix)
    t = lambda a: a[sel].T[::stride, ::stride]  # noqa: E731  -> [ix, iy]
    return t(Y), t(X), np.stack([t(c) for c in B]), np.stack([t(c) for c in E])


def _ring_source_ground(earth_layers, depth_m: float, radius_m: float, height_m: float, extent_km: float):
    jx, jy = ring_current_spectrum(FIGURE_GRID, DEFAULT_PARAMS["I0"], radius_m)
    sol = solve_sheet(FIGURE_GRID, jx, jy, height_m, DEFAULT_PARAMS["T"], list(earth_layers), depth=depth_m)
    return _region(sol, extent_km, extent_km, stride=2)


def _sheet_profile_width(radius_m: float) -> float:
    return 0.72 * radius_m


def _sheet_density(Rs: np.ndarray, radius_m: float) -> np.ndarray:
    """Azimuthal sheet-current density (A/m) at radius ``Rs``.

    A Gaussian in radius, cut at ``radius_m`` and normalised so that the total
    azimuthal current crossing any ray from the centre is I0.
    """
    from scipy.special import erf

    a = _sheet_profile_width(radius_m)
    total = DEFAULT_PARAMS["I0"].real
    peak = total / (0.5 * np.sqrt(np.pi) * a * erf(radius_m / a))
    return np.where(Rs <= radius_m, peak * np.exp(-((Rs / a) ** 2)), 0.0)


def _sheet_stream_function(radius_m: float):
    """psi(rho) = integral_rho^inf J_phi d rho' (A), so J = curl(psi z_hat) is the azimuthal sheet."""
    from scipy.special import erf

    a = _sheet_profile_width(radius_m)
    total = DEFAULT_PARAMS["I0"].real
    norm = erf(radius_m / a)

    def psi(x, y):
        rho = np.hypot(x, y)
        inside = total * (norm - erf(np.minimum(rho, radius_m) / a)) / norm
        return np.where(rho <= radius_m, inside, 0.0)

    return psi


def _azimuthal_sheet(radius_m: float, grid_n: int):
    """Arrow grid of the azimuthal sheet (for drawing) in (x, y) metres."""
    grid = np.linspace(-radius_m, radius_m, grid_n)
    Xs, Ys = np.meshgrid(grid, grid)
    Rs = np.hypot(Xs, Ys)
    mask = (Rs <= radius_m) & (Rs > 0)
    safe_r = np.where(Rs == 0.0, 1.0, Rs)
    Jmag = _sheet_density(Rs, radius_m)
    Jx = np.where(mask, -Ys / safe_r * Jmag, 0.0)
    Jy = np.where(mask, Xs / safe_r * Jmag, 0.0)
    return Xs, Ys, Jx, Jy, mask


def _sheet_source_ground(earth_layers, depth_m: float, radius_m: float, height_m: float, extent_km: float):
    jx, jy = sampled_stream_function_spectrum(FIGURE_GRID, _sheet_stream_function(radius_m))
    sol = solve_sheet(FIGURE_GRID, jx, jy, height_m, DEFAULT_PARAMS["T"], list(earth_layers), depth=depth_m)
    return _region(sol, extent_km, extent_km, stride=2)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------


def _display_units(si_values: np.ndarray, kind: str) -> tuple[float, str]:
    """(factor, unit) that bring ``si_values`` into readable display units."""
    factor, unit = _DISPLAY_UNITS[kind]
    peak = float(np.nanmax(np.abs(si_values))) * factor
    if not np.isfinite(peak) or peak == 0.0:
        return factor, unit
    exponent = int(np.floor(np.log10(peak)))
    if -2 <= exponent <= 3:
        return factor, unit
    return factor * 10.0 ** (-exponent), f"10$^{{{exponent}}}$ {unit}"


def _png(written: list[Path]) -> Path:
    return next(p for p in written if p.suffix == ".png")


def _map_axes(ax, title: str | None = None, hstep: float | None = None, vstep: float | None = None) -> None:
    """Map-view axes: equal aspect, closed frame, no grid, east right and north up."""
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.set_xlabel(EAST_LABEL)
    ax.set_ylabel(NORTH_LABEL)
    if hstep:
        ax.xaxis.set_major_locator(MultipleLocator(hstep))
    if vstep:
        ax.yaxis.set_major_locator(MultipleLocator(vstep))
    if title:
        ax.set_title(title)


def _colorbar(ax, mappable, label: str, nticks: int = 5):
    """Colorbar hugging the right edge of an equal-aspect map axes."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    rel = abs(y1 - y0) / abs(x1 - x0)  # axes height / width for aspect "equal"
    cax = ax.inset_axes([1.0 + 0.025 * rel, 0.0, 0.04 * rel, 1.0])
    cb = ax.figure.colorbar(mappable, cax=cax)
    cb.set_label(label)
    cb.locator = MaxNLocator(nticks)
    cb.update_ticks()
    cb.outline.set_linewidth(0.5)
    cb.ax.grid(False)
    return cb


def _magnitude_fill(ax, H, V, mag, cmap: str, nlevels: int = 12):
    """Filled contours of a non-negative magnitude, starting at zero."""
    vmax = float(np.nanmax(mag))
    levels = MaxNLocator(nlevels).tick_values(0.0, vmax if vmax > 0 else 1.0)
    return ax.contourf(H, V, mag, levels=levels, cmap=cmap, zorder=0)


def _direction_arrows(ax, H, V, U, W, spacing: float, where=None) -> None:
    """Unit-length direction arrows (white, dark outline) on a filled map."""
    norm = np.hypot(U, W)
    keep = norm > 0
    if where is not None:
        keep &= where
    uh = np.divide(U, norm, out=np.zeros_like(U, dtype=float), where=norm > 0)
    uv = np.divide(W, norm, out=np.zeros_like(W, dtype=float), where=norm > 0)
    length = 0.78 * spacing
    ax.quiver(
        H[keep],
        V[keep],
        uh[keep] * length,
        uv[keep] * length,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        units="xy",
        width=0.085 * spacing,
        headwidth=3.6,
        headlength=3.8,
        headaxislength=3.4,
        pivot="mid",
        color=PALETTE["white"],
        edgecolor=PALETTE["ink"],
        linewidth=0.35,
        zorder=3,
    )


def _ground_map(ax, H_m, V_m, Fh, Fv, kind: str, quantity: str, title: str, step: int = 2, tick_km: float = 500.0):
    """|F| as filled colour plus direction arrows. H = east, V = north (m)."""
    mag = np.hypot(Fh, Fv)
    factor, unit = _display_units(mag, kind)
    Hk, Vk = H_m / 1000.0, V_m / 1000.0
    cs = _magnitude_fill(ax, Hk, Vk, mag * factor, GROUND_CMAP)
    spacing = step * float(Hk[0, 1] - Hk[0, 0])
    sl = (slice(step // 2, None, step), slice(step // 2, None, step))
    _direction_arrows(ax, Hk[sl], Vk[sl], Fh[sl], Fv[sl], spacing)
    _map_axes(ax, title, hstep=tick_km, vstep=tick_km)
    ax.set_xlim(Hk.min(), Hk.max())
    ax.set_ylim(Vk.min(), Vk.max())
    _colorbar(ax, cs, f"{quantity} ({unit})")
    return cs


def _sheet_source_map(ax, Xs, Ys, Jx, Jy, mask, radius_km: float, height_km: float) -> None:
    """Azimuthal ionospheric sheet: |J| filled, direction arrows, rim circle."""
    radius_m = radius_km * 1000.0
    fine = np.linspace(-radius_m, radius_m, 241)
    XF, YF = np.meshgrid(fine, fine)
    RF = np.hypot(XF, YF)
    JF = np.where(RF <= radius_m, _sheet_density(RF, radius_m), np.nan)
    factor, unit = _display_units(JF, "J_sheet")
    cs = _magnitude_fill(ax, YF / 1000.0, XF / 1000.0, JF * factor, SOURCE_CMAP, nlevels=10)
    rim = Circle((0.0, 0.0), radius_km, transform=ax.transData)
    cs.set_clip_path(rim)
    spacing = float(Xs[0, 1] - Xs[0, 0]) / 1000.0
    _direction_arrows(ax, Ys / 1000.0, Xs / 1000.0, Jy, Jx, spacing, where=mask)
    ax.add_patch(Circle((0.0, 0.0), radius_km, fill=False, edgecolor=PALETTE["ink"], linewidth=0.6, zorder=2))
    _map_axes(ax, f"Ionospheric sheet, h = {height_km:.0f} km", hstep=200.0, vstep=200.0)
    lim = 1.08 * radius_km
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    _colorbar(ax, cs, f"|J| ({unit})")


def _two_map_figure(height_mm: float = 80.0):
    """1 x 2 figure of two square map panels."""
    fig, axes = plt.subplots(1, 2, figsize=figure_size("double", height_mm), layout="constrained")
    fig.get_layout_engine().set(w_pad=2.0 / 72, h_pad=2.0 / 72, wspace=0.08)
    return fig, axes


def current_symbol(ax, x: float, y: float, out_of_page: bool, color: str = SOURCE_COLOR, size: float = 5.5,
                   zorder: float = 5, clip_on: bool = True) -> None:
    """A current normal to the page: a circled dot (out of the page) or a circled cross (into it)."""
    common = dict(linestyle="none", zorder=zorder, clip_on=clip_on)
    ax.plot([x], [y], marker="o", markersize=size, markerfacecolor=PALETTE["white"], markeredgecolor=color,
            markeredgewidth=0.9, **common)
    if out_of_page:
        ax.plot([x], [y], marker="o", markersize=0.34 * size, color=color, markeredgewidth=0.0, **common)
    else:
        ax.plot([x], [y], marker="x", markersize=0.62 * size, color=color, markeredgewidth=0.9, **common)


def direction_arrowhead(ax, x0: float, y0: float, dx: float, dy: float, color: str = SOURCE_COLOR,
                        linewidth: float = 1.6, size: float = 10.0, zorder: float = 4.5) -> None:
    """A filled arrowhead on a drawn line, pointing from (x0, y0) along (dx, dy) (data units)."""
    ax.annotate(
        "", xy=(x0 + dx, y0 + dy), xytext=(x0 - dx, y0 - dy), annotation_clip=False, zorder=zorder,
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color=color, linewidth=linewidth,
                        shrinkA=0.0, shrinkB=0.0, mutation_scale=size),
    )


def _draw_u_current(ax, L_km: float, arrow: bool = True) -> None:
    """Electrojet footprint (line, arrow eastward along I0) and field-aligned current
    foot points: a circled cross where the current flows down into the west end, a
    circled dot where it flows up out of the east end (map view from above)."""
    ax.plot([-L_km / 2, L_km / 2], [0.0, 0.0], color=SOURCE_COLOR, linewidth=1.6, solid_capstyle="butt", zorder=4)
    if arrow:
        direction_arrowhead(ax, 0.0, 0.0, 0.06 * L_km, 0.0)
    current_symbol(ax, -L_km / 2, 0.0, out_of_page=False)
    current_symbol(ax, L_km / 2, 0.0, out_of_page=True)


# ---------------------------------------------------------------------------
# Figures: finite electrojet (PV98 U-current)
# ---------------------------------------------------------------------------


def plot_ground_current_pattern(
    out_path: str,
    earth_layers: list[tuple[float, float]] = DEFAULT_LAYERS,
    depth_m: float = 10_000.0,
    east_km: float = 1500.0,
    north_km: float = 1000.0,
) -> Path:
    """Induced earth current at one depth under the PV98 U-current: (a) Re J, (b) Im J.

    Exact layered-earth solution; J = sigma(depth) E is horizontal. The
    electrojet (line) and the field-aligned-current foot points (circles) are
    drawn at their ground projection.
    """
    apply_style()
    p = DEFAULT_PARAMS
    sol = u_current_solution(p["I0"], p["L"], p["h"], p["T"], earth_layers, depth=depth_m, grid=FIGURE_GRID)
    H, V, _, E = _region(sol, east_km, north_km, stride=3)
    J = sol.sigma * E
    fig, axes = plt.subplots(2, 1, figsize=figure_size("double", 150), layout="constrained")
    fig.get_layout_engine().set(w_pad=2.0 / 72, h_pad=3.0 / 72, hspace=0.06)
    for ax, (part, take), letter in zip(axes, (("Re", np.real), ("Im", np.imag)), "ab", strict=True):
        _ground_map(
            ax, H, V, take(J[1]), take(J[0]), "J_ground", f"|{part} J|",
            f"{part} J at z = {depth_m / 1000:.0f} km", step=2,
        )
        _draw_u_current(ax, p["L"] / 1000.0)
        panel_label(ax, letter)
    return _png(save_figure(fig, out_path))


def plot_return_current_profile(
    out_path: str,
    earth_layers: list[tuple[float, float]] = DEFAULT_LAYERS,
    periods: tuple[float, ...] = (60.0, 300.0, 3600.0),
) -> Path:
    """Where the return current flows, for the PV98 U-current.

    (a) Depth-integrated earth current K_y across the electrojet midpoint (y = 0),
    Re and Im, at the default period. (b) Earth current crossing y = 0 within
    |x| < X, divided by I0 (real part), for several periods, with the CIM
    image-sheet value -1 + (2/pi) arctan(2X/L) for reference.
    """
    apply_style()
    p = DEFAULT_PARAMS
    half_widths = np.arange(0.0, 3000.0 + 1e-9, 20.0) * 1000.0
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=figure_size("double", 72), layout="constrained")
    fig.get_layout_engine().set(w_pad=2.0 / 72, h_pad=2.0 / 72, wspace=0.08)

    sol = u_current_solution(p["I0"], p["L"], p["h"], p["T"], earth_layers, grid=FIGURE_GRID)
    x_km = np.linspace(-1000.0, 1000.0, 201)
    K = sol.at_points(x_km * 1000.0, 0.0, which="K")
    ax_a.plot(x_km, K[1].real, color=PALETTE["ink"], label="Re $K_y$")
    ax_a.plot(x_km, K[1].imag, color=PALETTE["ink_secondary"], linestyle=(0, (4, 1.5)), label="Im $K_y$")
    ax_a.axhline(0.0, **dict(color=PALETTE["reference"], linewidth=0.6))
    ax_a.set_xlabel(NORTH_LABEL)
    ax_a.set_ylabel("$K_y$ at y = 0 (A m$^{-1}$)")
    ax_a.set_title(f"Across the midpoint, T = {p['T']:.0f} s")
    ax_a.xaxis.set_major_locator(MultipleLocator(500.0))
    ax_a.legend(loc="lower right", frameon=False)

    for T, style in zip(periods, PERIOD_STYLES, strict=False):
        s = u_current_solution(p["I0"], p["L"], p["h"], T, earth_layers, grid=FIGURE_GRID)
        ir = return_current_across_midplane(s, half_widths) / p["I0"]
        ax_b.plot(half_widths / 1000.0, ir.real, label=f"T = {T:.0f} s", **style)
    image = image_return_current_across_midplane(p["I0"], p["L"], half_widths) / p["I0"]
    ax_b.plot(half_widths / 1000.0, image.real, color=PALETTE["reference"], linewidth=0.9, linestyle=(0, (6, 2)),
              label="Image sheet")
    ax_b.axhline(0.0, color=PALETTE["reference"], linewidth=0.6)
    ax_b.set_xlim(0.0, half_widths[-1] / 1000.0)
    ax_b.set_ylim(-1.05, 0.05)
    ax_b.set_xlabel("Half-width X (km)")
    ax_b.set_ylabel("Earth current through |x| < X, Re / $I_0$")
    ax_b.set_title("Return current under the midpoint")
    ax_b.xaxis.set_major_locator(MultipleLocator(1000.0))
    ax_b.legend(loc="lower right", frameon=False)
    panel_label(ax_a, "a")
    panel_label(ax_b, "b")
    return _png(save_figure(fig, out_path))


def plot_ionospheric_current_pattern(
    out_path: str,
    current_width_km: float = 120.0,
    current_length_km: float = 1000.0,
) -> Path:
    """Schematic map of the source electrojet current in the ionosphere.

    The electrojet is drawn as a narrow Gaussian sheet along +y (east) so the
    line current can be seen as a 2-D vector field; the width is for display only.
    """
    apply_style()
    params = dict(DEFAULT_PARAMS)
    north_km = np.linspace(-500.0, 500.0, 41)
    east_km = np.linspace(-current_length_km / 2.0, current_length_km / 2.0, 61)
    H, V = np.meshgrid(east_km, north_km)

    width = max(current_width_km, 1.0)
    Jy = np.exp(-((V / width) ** 2)) * params["I0"].real / (np.sqrt(np.pi) * width)  # A km^-1
    Jx = np.zeros_like(Jy)
    mag = np.abs(Jy) / 1000.0  # A m^-1

    fig, ax = plt.subplots(figsize=figure_size("single", 62), layout="constrained")
    fig.get_layout_engine().set(w_pad=2.0 / 72, h_pad=2.0 / 72)
    factor, unit = _display_units(mag, "J_sheet")
    cs = _magnitude_fill(ax, H, V, mag * factor, SOURCE_CMAP, nlevels=10)
    sv, sh = 2, max(1, int(round(100.0 / (east_km[1] - east_km[0]))))
    sl = (slice(None, None, sv), slice(sh // 2, None, sh))
    _direction_arrows(
        ax, H[sl], V[sl], Jy[sl], Jx[sl], spacing=sh * (east_km[1] - east_km[0]), where=mag[sl] > 0.05 * mag.max()
    )
    _map_axes(ax, hstep=250.0, vstep=250.0)
    ax.set_xlim(east_km.min(), east_km.max())
    ax.set_ylim(north_km.min(), north_km.max())
    _colorbar(ax, cs, f"|J| ({unit})", nticks=4)
    return _png(save_figure(fig, out_path))


# ---------------------------------------------------------------------------
# Figures: circular sources (illustrations of horizontal loop closure)
# ---------------------------------------------------------------------------


def plot_circular_ionospheric_and_ground_current(
    out_path: str,
    earth_layers: list[tuple[float, float]] = DEFAULT_LAYERS,
    ground_depth_m: float = 10_000.0,
    source_radius_km: float = 250.0,
    source_height_m: float = 110_000.0,
    n_source_arrows: int = 28,
    extent_km: float = 1000.0,
) -> Path:
    """(a) A circular ionospheric line current; (b) the induced earth current Re J at one depth."""
    apply_style()
    params = dict(DEFAULT_PARAMS)
    H, V, _, E = _ring_source_ground(earth_layers, ground_depth_m, source_radius_km * 1000.0, source_height_m, extent_km)
    J = conductivity_at(earth_layers, ground_depth_m) * E

    fig, (source_ax, ground_ax) = _two_map_figure()
    # (a) Ring plus direction arrowheads; current along +phi (north -> east -> south).
    theta = np.linspace(0.0, 2.0 * np.pi, n_source_arrows, endpoint=False)
    xn, ye = source_radius_km * np.cos(theta), source_radius_km * np.sin(theta)
    un, ve = -np.sin(theta), np.cos(theta)
    ring = np.linspace(0.0, 2.0 * np.pi, 361)
    source_ax.plot(source_radius_km * np.sin(ring), source_radius_km * np.cos(ring), color=SOURCE_COLOR,
                   linewidth=1.4, zorder=2)
    arrow_len = 0.28 * source_radius_km
    source_ax.quiver(
        ye, xn, ve * arrow_len, un * arrow_len, angles="xy", scale_units="xy", scale=1.0, pivot="mid",
        color=SOURCE_COLOR, width=0.006, headwidth=4.0, headlength=4.5, headaxislength=4.0, zorder=3,
    )
    source_ax.plot([0.0], [0.0], marker="+", markersize=6, color=PALETTE["ink_secondary"], linestyle="none")
    source_ax.text(0.5, 0.46, f"I = {params['I0'].real / 1e6:.0f} MA", transform=source_ax.transAxes,
                   ha="center", va="top", fontsize=FONTS["annotation_pt"], color=PALETTE["ink"])
    _map_axes(source_ax, f"Ionospheric loop, h = {source_height_m / 1000:.0f} km", hstep=100.0, vstep=100.0)
    lim = 1.25 * source_radius_km
    source_ax.set_xlim(-lim, lim)
    source_ax.set_ylim(-lim, lim)

    _ground_map(ground_ax, H, V, J[1].real, J[0].real, "J_ground", "|Re J|",
                f"Ground, z = {ground_depth_m / 1000:.0f} km", step=3)
    panel_label(source_ax, "a")
    panel_label(ground_ax, "b")
    return _png(save_figure(fig, out_path))


def plot_2d_ionospheric_and_ground_current(
    out_path: str,
    earth_layers: list[tuple[float, float]] = DEFAULT_LAYERS,
    ground_depth_m: float = 10_000.0,
    source_radius_km: float = 350.0,
    source_height_m: float = 110_000.0,
    source_grid_n: int = 21,
    extent_km: float = 1000.0,
) -> Path:
    """(a) An azimuthal ionospheric sheet current (A/m); (b) the induced earth current Re J."""
    apply_style()
    radius_m = source_radius_km * 1000.0
    Xs, Ys, Jx, Jy, mask = _azimuthal_sheet(radius_m, source_grid_n)
    H, V, _, E = _sheet_source_ground(earth_layers, ground_depth_m, radius_m, source_height_m, extent_km)
    G = conductivity_at(earth_layers, ground_depth_m) * E

    fig, (source_ax, ground_ax) = _two_map_figure()
    _sheet_source_map(source_ax, Xs, Ys, Jx, Jy, mask, source_radius_km, source_height_m / 1000.0)
    _ground_map(ground_ax, H, V, G[1].real, G[0].real, "J_ground", "|Re J|",
                f"Ground, z = {ground_depth_m / 1000:.0f} km", step=3)
    panel_label(source_ax, "a")
    panel_label(ground_ax, "b")
    return _png(save_figure(fig, out_path))


def plot_2d_ionospheric_current_and_electric_field(
    out_path: str,
    earth_layers: list[tuple[float, float]] = DEFAULT_LAYERS,
    ground_depth_m: float = 0.0,
    source_radius_km: float = 350.0,
    source_height_m: float = 110_000.0,
    source_grid_n: int = 21,
    extent_km: float = 1000.0,
) -> Path:
    """(a) The azimuthal ionospheric sheet; (b) the induced horizontal electric field Re E."""
    apply_style()
    radius_m = source_radius_km * 1000.0
    Xs, Ys, Jx, Jy, mask = _azimuthal_sheet(radius_m, source_grid_n)
    H, V, _, E = _sheet_source_ground(earth_layers, ground_depth_m, radius_m, source_height_m, extent_km)

    fig, (source_ax, field_ax) = _two_map_figure()
    _sheet_source_map(source_ax, Xs, Ys, Jx, Jy, mask, source_radius_km, source_height_m / 1000.0)
    title = "Ground surface" if ground_depth_m == 0 else f"Ground, z = {ground_depth_m / 1000:.0f} km"
    _ground_map(field_ax, H, V, E[1].real, E[0].real, "E", "|Re E|", title, step=3)
    panel_label(source_ax, "a")
    panel_label(field_ax, "b")
    return _png(save_figure(fig, out_path))


def _style_3d_axes(ax) -> None:
    """White panes, light grid, compact ticks for a print-size 3-D axes."""
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor(PALETTE["reference"])
        axis.pane.set_linewidth(0.5)
        axis._axinfo["grid"].update(color=PALETTE["grid"], linewidth=0.4)
        axis.line.set_linewidth(0.6)
        axis.line.set_color(PALETTE["ink"])
    ax.tick_params(axis="both", which="major", pad=0.5)
    ax.tick_params(axis="z", which="major", pad=1.5)


def _panel_label_3d(fig, x: float, letter: str) -> None:
    """Panel label in figure coordinates (3-D axes shrink to their aspect)."""
    fig.text(x, 0.985, f"({letter})", ha="left", va="top", fontsize=FONTS["panel_label_pt"], fontweight="bold")


def plot_uniform_earth_helix_3d(
    out_path: str,
    earth_layers: list[tuple[float, float]] = ((100.0, float("inf")),),
    source_radius_km: float = 350.0,
    source_height_m: float = 110_000.0,
    depth_km: float = 250.0,
    grid_n: int = 10,
    depth_slices: tuple[float, ...] = tuple(float(v) for v in range(0, 251, 25)),
    report_slice_maxima: bool = False,
    report_probe_profile: bool = False,
) -> Path:
    """3-D view: a circular ionospheric current and the earth current on depth slices.

    The ground arrows are the horizontal (map-view) direction of Re(J) on each
    depth slice, drawn at unit length: actual spatial directions, not a complex
    phasor decomposition. Exact solution for the ring current over the given earth.
    """
    apply_style()
    params = dict(DEFAULT_PARAMS)
    radius_m = source_radius_km * 1000.0
    layers = list(earth_layers)
    jx_hat, jy_hat = ring_current_spectrum(FIGURE_GRID, params["I0"], radius_m)

    probe = np.linspace(-250_000.0, 250_000.0, grid_n)
    Xg, Yg = np.meshgrid(probe, probe)  # x north, y east
    slice_fields = []
    slice_maxima = []
    probe_profile = []
    probe_x_km = 0.5 * source_radius_km
    for depth in depth_slices:
        sol = solve_sheet(FIGURE_GRID, jx_hat, jy_hat, source_height_m, params["T"], layers, depth=depth * 1000.0)
        e_field = sol.at_points(Xg, Yg, which="E")
        jx = sol.sigma * np.real(e_field[0])
        jy = sol.sigma * np.real(e_field[1])
        slice_maxima.append((depth, float(np.max(np.hypot(jx, jy)))))
        e_probe = sol.at_points(np.array([probe_x_km * 1000.0]), np.array([0.0]), which="E")
        probe_profile.append((depth, float(sol.sigma * np.hypot(e_probe[0].real, e_probe[1].real)[0])))
        slice_fields.append((depth, jx, jy))

    fig = plt.figure(figsize=figure_size("double", 96))
    ax1 = fig.add_axes((0.01, 0.07, 0.47, 0.93), projection="3d")
    ax2 = fig.add_axes((0.49, 0.07, 0.51, 0.93), projection="3d")
    for ax in (ax1, ax2):
        ax.set_facecolor((1.0, 1.0, 1.0, 0.0))

    # (a) Ionospheric ring at height h (east on the first axis, north on the second).
    h_km = source_height_m / 1000.0
    ring = np.linspace(0.0, 2.0 * np.pi, 361)
    ax1.plot(source_radius_km * np.sin(ring), source_radius_km * np.cos(ring), np.full_like(ring, h_km),
             color=SOURCE_COLOR, linewidth=1.3)
    th = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    ax1.quiver(
        source_radius_km * np.sin(th), source_radius_km * np.cos(th), np.full_like(th, h_km),
        np.cos(th), -np.sin(th), np.zeros_like(th),
        length=0.3 * source_radius_km, normalize=True, pivot="middle", color=SOURCE_COLOR,
        linewidth=1.1, arrow_length_ratio=0.4,
    )
    ref = dict(color=PALETTE["reference"], linewidth=0.6, linestyle=(0, (3, 2)))
    ax1.plot(source_radius_km * np.sin(ring), source_radius_km * np.cos(ring), np.zeros_like(ring), **ref)
    ax1.plot([0.0, 0.0], [0.0, 0.0], [0.0, h_km], **ref)
    ax1.scatter([0.0], [0.0], [h_km], s=6, color=PALETTE["ink_secondary"], depthshade=False)
    ax1.set_xlabel("East (km)", labelpad=-3)
    ax1.set_ylabel("North (km)", labelpad=-3)
    ax1.set_zlabel("Height (km)", labelpad=-3)
    lim = 1.1 * source_radius_km
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_zlim(0.0, 1.3 * h_km)
    for axis in (ax1.xaxis, ax1.yaxis):
        axis.set_major_locator(MultipleLocator(200.0))
    ax1.zaxis.set_major_locator(MultipleLocator(50.0))
    ax1.view_init(elev=22, azim=-55)
    ax1.set_box_aspect((1, 1, 0.55), zoom=0.95)
    _style_3d_axes(ax1)

    # (b) Unit-length horizontal direction of Re(J) on each depth slice.
    for z_val, jx, jy in slice_fields:
        strength = np.hypot(jx, jy)
        ax2.quiver(
            Yg / 1000.0, Xg / 1000.0, np.full_like(Xg, -z_val),
            np.divide(jy, strength, out=np.zeros_like(jy), where=strength > 0),
            np.divide(jx, strength, out=np.zeros_like(jx), where=strength > 0),
            np.zeros_like(jx),
            length=30.0, normalize=True, pivot="middle", color=GROUND_COLOR, linewidth=0.55,
            arrow_length_ratio=0.35,
        )
    ax2.set_xlabel("East (km)", labelpad=-3)
    ax2.set_ylabel("North (km)", labelpad=-3)
    ax2.set_zlabel("Depth (km)", labelpad=-1)
    for axis in (ax2.xaxis, ax2.yaxis):
        axis.set_major_locator(MultipleLocator(100.0))
    ax2.zaxis.set_major_locator(MultipleLocator(50.0))
    ax2.zaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{abs(v):.0f}"))
    ax2.set_zlim(-max(depth_slices), -min(depth_slices))
    ax2.view_init(elev=22, azim=-55)
    ax2.set_box_aspect((1, 1, 1.25), zoom=0.95)
    _style_3d_axes(ax2)

    _panel_label_3d(fig, 0.01, "a")
    _panel_label_3d(fig, 0.50, "b")
    step_km = depth_slices[1] - depth_slices[0] if len(depth_slices) > 1 else 0.0
    fig.text(
        0.012, 0.012,
        f"(b) Arrows: horizontal direction of Re(J), unit length, on {step_km:.0f} km depth slices in a "
        f"uniform half-space ({layers[0][0]:.0f} Ω m). The current is horizontal at every depth.",
        ha="left", va="bottom", fontsize=FONTS["annotation_pt"], color=PALETTE["ink_secondary"],
    )

    if report_slice_maxima:
        print("Maximum ground-current magnitude by depth slice:", flush=True)
        for d, m in slice_maxima:
            print(f"  depth = {d:6.1f} km : max |Re J| = {m:.6e}", flush=True)
    if report_probe_profile:
        print(f"Ground-current magnitude at x = {probe_x_km:.1f} km, y = 0 km:", flush=True)
        for d, m in probe_profile:
            print(f"  depth = {d:6.1f} km : |Re J| = {m:.6e}", flush=True)
    return _png(save_figure(fig, out_path))


# ---------------------------------------------------------------------------
# PV98 validation profiles
# ---------------------------------------------------------------------------


def plot_validation_profiles(
    out_dir: str,
    earth_layers: list[tuple[float, float]] = DEFAULT_LAYERS,
    y_values_km: tuple[float, float] = (100.0, 500.0),
) -> list[Path]:
    """PV98 Figs. 3-4 style: surface Bx, By, Bz, Ex, Ey along x, exact vs CIM."""
    apply_style()
    p = DEFAULT_PARAMS
    out = []
    x_km = np.linspace(-1000.0, 1000.0, 161)
    components = [("B", "x", 0), ("B", "y", 1), ("B", "z", 2), ("E", "x", 0), ("E", "y", 1)]
    exact = u_current_solution(p["I0"], p["L"], p["h"], p["T"], earth_layers, grid=FIGURE_GRID)
    methods = [("Exact", case_style("A")), ("CIM", case_style("B"))]
    parts = [("Re", np.real), ("Im", np.imag)]
    letters = "abcdefghij"
    for y_km in y_values_km:
        fields = {
            "Exact": exact.at_points(x_km * 1000.0, y_km * 1000.0),
            "CIM": field_from_U_current(p["I0"], p["L"], p["h"], p["T"], earth_layers, x_km * 1000.0, y_km * 1000.0),
        }
        fig, axes = plt.subplots(2, 5, figsize=figure_size("double", 92), sharex=True, layout="constrained")
        fig.get_layout_engine().set(w_pad=1.5 / 72, h_pad=1.5 / 72, wspace=0.04, hspace=0.04)
        for col, (quantity, comp, idx) in enumerate(components):
            values = {name: (B if quantity == "B" else E)[idx] for name, (B, E) in fields.items()}
            stacked = np.concatenate([np.concatenate([v.real, v.imag]) for v in values.values()])
            factor, unit = _display_units(stacked, quantity)
            for row, (part, take) in enumerate(parts):
                ax = axes[row, col]
                for name, style in methods:
                    ax.plot(x_km, take(values[name]) * factor, color=style["color"], linestyle=style["linestyle"],
                            label=name)
                series = np.concatenate([take(v) for v in values.values()])
                if not np.any(series):
                    ax.set_ylim(-1.0, 1.0)
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.set_ylabel(f"{part} ${quantity}_{comp}$ ({unit})")
                ax.xaxis.set_major_locator(MultipleLocator(1000.0))
                ax.xaxis.set_minor_locator(MultipleLocator(500.0))
                if row == 1:
                    ax.set_xlabel("x, north (km)")
                panel_label(ax, letters[row * 5 + col])
        handles = [Line2D([], [], color=style["color"], linestyle=style["linestyle"]) for _, style in methods]
        fig.legend(handles, ["Exact (layered earth)", "CIM"], loc="outside upper right", ncols=2)
        fig.text(0.01, 0.995, f"Surface profiles along x at y = {y_km:.0f} km", ha="left", va="top",
                 fontsize=FONTS["annotation_pt"], color=PALETTE["ink_secondary"])
        path = Path(out_dir) / f"pv1998_profiles_y{int(y_km)}km.png"
        out.append(_png(save_figure(fig, path)))
    return out
