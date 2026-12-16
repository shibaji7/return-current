"""Lay figures out at true size on A4 pages, to check print legibility.

Every PNG is placed at its physical size (pixels / dpi), stacked down A4
pages with 18 mm margins, and written to one PDF. Open it at 100 % zoom: that
is how the figure will look printed. ``--preview-dpi`` also writes one PNG per
page rasterized at that resolution (96 dpi ~ a typical screen at 100 %).

    python scripts/make_a4_proof.py outputs/return_current/*.png -o outputs/a4_proof.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from PIL import Image  # noqa: E402

A4_MM = (210.0, 297.0)
MARGIN_MM = 18.0
GAP_MM = 8.0
MM = 25.4


def _physical_size_mm(path: Path) -> tuple[float, float]:
    with Image.open(path) as im:
        dpi = im.info.get("dpi", (300, 300))[0] or 300
        return im.width / dpi * MM, im.height / dpi * MM


def _new_page():
    fig = plt.figure(figsize=(A4_MM[0] / MM, A4_MM[1] / MM))
    fig.text(0.5, 1 - 8 / A4_MM[1], "A4 proof - view at 100 % zoom", ha="center", va="center", fontsize=7, color="0.5")
    return fig


def build_proof(pngs: list[Path], out_pdf: Path, preview_dpi: float | None = None) -> list[Path]:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    previews: list[Path] = []
    pages = []
    fig, y_mm = _new_page(), MARGIN_MM
    for png in pngs:
        w_mm, h_mm = _physical_size_mm(png)
        if y_mm + h_mm > A4_MM[1] - MARGIN_MM and y_mm > MARGIN_MM:
            pages.append(fig)
            fig, y_mm = _new_page(), MARGIN_MM
        x0 = MARGIN_MM / A4_MM[0]
        ax = fig.add_axes([x0, 1 - (y_mm + h_mm) / A4_MM[1], w_mm / A4_MM[0], h_mm / A4_MM[1]])
        ax.imshow(mpimg.imread(png), interpolation="lanczos")
        ax.set_axis_off()
        fig.text(x0, 1 - (y_mm - 1.5) / A4_MM[1], f"{png.name}  ({w_mm:.0f} x {h_mm:.0f} mm)", fontsize=6.5, color="0.45")
        y_mm += h_mm + GAP_MM
    pages.append(fig)
    with PdfPages(out_pdf) as pdf:
        for i, page in enumerate(pages, start=1):
            pdf.savefig(page, dpi=300)
            if preview_dpi:
                prev = out_pdf.with_name(f"{out_pdf.stem}_page{i}_{int(preview_dpi)}dpi.png")
                page.savefig(prev, dpi=preview_dpi)
                previews.append(prev)
            plt.close(page)
    return previews


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pngs", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("outputs/a4_proof.pdf"))
    parser.add_argument("--preview-dpi", type=float, default=None)
    args = parser.parse_args()
    pngs = sorted(p for p in args.pngs if not p.name.startswith("a4_proof"))  # never proof our own previews
    previews = build_proof(pngs, args.output, args.preview_dpi)
    print(args.output)
    for p in previews:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
