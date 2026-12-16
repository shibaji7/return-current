"""Journal figure style, shared by ``return_current`` and ``electrojet_cim``.

Usage::

    from return_current.style import apply_style, figure_size, save_figure

    apply_style()
    fig, ax = plt.subplots(figsize=figure_size("double", 90))
    ...
    save_figure(fig, "outputs/return_current/my_figure")   # -> .png and .pdf

Figures are built at their final printed size (see ``configs/style.toml``), so
fonts stated in points are the sizes that appear on an A4 page at 100 % zoom.
:func:`check_print_legibility` reports any text smaller than the configured
minimum, and the test-suite runs it on every figure.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text

from .config import style_config

MM_PER_INCH = 25.4

_STYLE = style_config()["style"]
PALETTE: dict[str, str] = dict(_STYLE["palette"])
FIGURE: dict[str, float] = dict(_STYLE["figure"])
FONTS: dict = dict(_STYLE["fonts"])
LINES: dict[str, float] = dict(_STYLE["lines"])
OUTPUT: dict = dict(_STYLE["output"])
CASE_STYLES: dict[str, dict[str, str]] = {name: dict(v) for name, v in _STYLE["cases"].items()}


def mm_to_in(mm: float) -> float:
    return mm / MM_PER_INCH


def figure_size(width: str | float = "double", height_mm: float = 90.0) -> tuple[float, float]:
    """(width, height) in inches. ``width`` is "single", "onehalf", "double"
    or a number of millimetres."""
    if isinstance(width, str):
        key = {"single": "single_column_mm", "onehalf": "onehalf_column_mm", "double": "double_column_mm"}[width]
        width_mm = FIGURE[key]
    else:
        width_mm = float(width)
    if height_mm > FIGURE["max_height_mm"]:
        raise ValueError(f"height {height_mm} mm exceeds the A4 type area ({FIGURE['max_height_mm']} mm)")
    return mm_to_in(width_mm), mm_to_in(height_mm)


def case_style(name: str) -> dict[str, str]:
    """Colour and line style for case "A", "B" or "C" (fixed, never cycled)."""
    return dict(CASE_STYLES[name])


@lru_cache(maxsize=1)
def font_family() -> str:
    """First installed family from the configured preference list."""
    for family in FONTS["family"]:
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
        except ValueError:
            continue
        return family
    return "DejaVu Sans"


def apply_style() -> None:
    """Set matplotlib rcParams for print-sized journal figures."""
    family = font_family()
    ink = PALETTE["ink"]
    mpl.rcParams.update(
        {
            # Fonts: one sans-serif family for text and maths, embedded as
            # TrueType (type 42) so journals accept the PDF and text stays editable.
            "font.family": "sans-serif",
            "font.sans-serif": [family, "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": family,
            "mathtext.it": f"{family}:italic",
            "mathtext.bf": f"{family}:bold",
            "mathtext.sf": family,
            "mathtext.cal": family,
            "mathtext.tt": "DejaVu Sans Mono",
            "mathtext.fallback": "stixsans",
            "text.usetex": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": FONTS["base_pt"],
            "axes.titlesize": FONTS["label_pt"],
            "axes.labelsize": FONTS["label_pt"],
            "xtick.labelsize": FONTS["tick_pt"],
            "ytick.labelsize": FONTS["tick_pt"],
            "legend.fontsize": FONTS["legend_pt"],
            "legend.title_fontsize": FONTS["legend_pt"],
            "figure.titlesize": FONTS["panel_label_pt"],
            # Colours
            "figure.facecolor": PALETTE["white"],
            "axes.facecolor": PALETTE["white"],
            "savefig.facecolor": PALETTE["white"],
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            # Axes: open frame, light grid behind the data
            "axes.linewidth": LINES["axes_pt"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": LINES["grid_pt"],
            "grid.linestyle": "-",
            "axes.titlepad": 4.0,
            "axes.labelpad": 3.0,
            "axes.formatter.use_mathtext": True,
            "axes.formatter.limits": (-3, 4),
            # Ticks
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": LINES["tick_major_len_pt"],
            "ytick.major.size": LINES["tick_major_len_pt"],
            "xtick.minor.size": LINES["tick_minor_len_pt"],
            "ytick.minor.size": LINES["tick_minor_len_pt"],
            "xtick.major.width": LINES["axes_pt"],
            "ytick.major.width": LINES["axes_pt"],
            "xtick.minor.width": LINES["axes_pt"] * 0.8,
            "ytick.minor.width": LINES["axes_pt"] * 0.8,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            # Lines and legend
            "lines.linewidth": LINES["data_pt"],
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "butt",
            "legend.frameon": False,
            "legend.handlelength": 2.6,
            "legend.handletextpad": 0.5,
            "legend.columnspacing": 1.4,
            "legend.borderaxespad": 0.3,
            # Layout and output
            "figure.constrained_layout.use": False,
            "figure.dpi": 100,
            "savefig.dpi": OUTPUT["png_dpi"],
            "savefig.bbox": None,
        }
    )


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.02, **kwargs) -> Text:
    """Bold "(a)"-style panel label just outside the top-left of ``ax``."""
    return ax.text(
        x,
        y,
        f"({letter})",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=FONTS["panel_label_pt"],
        fontweight="bold",
        **kwargs,
    )


def reference_line_kwargs() -> dict:
    return {"color": PALETTE["reference"], "linewidth": LINES["reference_pt"], "linestyle": (0, (3, 2)), "zorder": 1}


def check_print_legibility(fig, min_pt: float | None = None, max_width_mm: float | None = None) -> list[str]:
    """Return a list of problems that would make ``fig`` illegible in print:
    visible text below ``min_pt`` points, or a figure wider than
    ``max_width_mm`` (default: the double-column width). Empty list == OK."""
    min_pt = FONTS["min_pt"] if min_pt is None else min_pt
    max_width_mm = FIGURE["double_column_mm"] if max_width_mm is None else max_width_mm
    problems: list[str] = []
    width_mm = fig.get_figwidth() * MM_PER_INCH
    if width_mm > max_width_mm + 0.5:
        problems.append(f"figure is {width_mm:.0f} mm wide (max {max_width_mm:.0f} mm)")
    seen: set[int] = set()
    for text in fig.findobj(Text):
        if id(text) in seen or not text.get_visible() or not text.get_text().strip():
            continue
        seen.add(id(text))
        size = text.get_fontsize()
        if size < min_pt - 1e-9:
            problems.append(f"text {text.get_text()!r} is {size:.1f} pt (< {min_pt} pt)")
    return problems


def save_figure(fig, path_stem: str | Path, formats: list[str] | None = None, close: bool = True) -> list[Path]:
    """Save ``fig`` as ``<path_stem>.<fmt>`` for each format (default PNG at
    the configured dpi plus vector PDF). A suffix on ``path_stem`` is
    replaced. Returns the written paths."""
    stem = Path(path_stem)
    if stem.suffix in {".png", ".pdf", ".svg", ".eps"}:
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats or OUTPUT["formats"]:
        out = stem.with_suffix(f".{fmt}")
        fig.savefig(out, dpi=OUTPUT["png_dpi"] if fmt == "png" else None)
        written.append(out)
    if close:
        plt.close(fig)
    return written
