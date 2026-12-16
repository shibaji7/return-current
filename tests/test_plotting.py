"""Figure tests: every figure renders for every case and period (handoff
criterion 7), is legible at print size, and the paper-facing output follows
D. Boteler's J-only decision (2026-07-08)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from return_current import plotting as P  # noqa: E402
from return_current.cases import all_cases  # noqa: E402
from return_current.style import check_print_legibility, figure_size  # noqa: E402

ZMAX = 300e3
PROJECT_ROOT = Path(__file__).resolve().parents[1]

BUILDERS = {
    "abs_phase": lambda T: P.abs_phase_figure(all_cases(), T, ZMAX),
    "cumulative_J": lambda T: P.cumulative_re_im_figure(all_cases(), T, ZMAX, "J"),
    "helical_J": lambda T: P.helical_figure(all_cases(), T, ZMAX, "J"),
    "convergence": lambda T: P.convergence_figure(all_cases(), [300.0, T], ZMAX),
    "cumulative_E (diagnostic)": lambda T: P.cumulative_re_im_figure(all_cases(), T, ZMAX, "E"),
    "helical_E (diagnostic)": lambda T: P.helical_figure(all_cases(), T, ZMAX, "E"),
}


@pytest.mark.parametrize("T", [300.0, 3600.0])
@pytest.mark.parametrize("name", list(BUILDERS))
def test_figure_is_print_legible(name: str, T: float) -> None:
    """No text below the minimum point size, and no wider than a journal
    double column (174 mm), so it reads on an A4 page at 100 % zoom."""
    fig = BUILDERS[name](T)
    try:
        assert check_print_legibility(fig) == []
    finally:
        plt.close(fig)


def test_legibility_check_catches_problems() -> None:
    fig = plt.figure(figsize=(10, 4))  # 254 mm wide
    fig.text(0.5, 0.5, "tiny", fontsize=4)
    problems = check_print_legibility(fig)
    plt.close(fig)
    assert any("wide" in p for p in problems)
    assert any("tiny" in p for p in problems)


def test_figure_size_rejects_pages_taller_than_a4() -> None:
    with pytest.raises(ValueError):
        figure_size("double", 300.0)


def test_build_all_figures_paper_and_diagnostics(tmp_path: Path) -> None:
    pngs = P.build_all_figures(all_cases(), [300.0, 3600.0], ZMAX, str(tmp_path), include_diagnostics=True)
    assert len(pngs) == 11
    for png in pngs:
        assert png.suffix == ".png" and png.stat().st_size > 10_000
        pdf = png.with_suffix(".pdf")
        assert pdf.exists() and pdf.stat().st_size > 5_000
    paper = sorted(p.name for p in tmp_path.glob("*.png"))
    assert paper == sorted(
        [f"{stem}_{tag}.png" for stem in ("abs_phase", "cumulative_J_re_im", "helical_J_3d") for tag in ("300s", "3600s")]
        + ["capture_convergence.png"]
    )
    assert all("_E_" in p.name for p in (tmp_path / "diagnostics").glob("*.png"))


def test_default_build_is_j_only(tmp_path: Path) -> None:
    pngs = P.build_all_figures(all_cases(), [300.0], ZMAX, str(tmp_path))
    assert len(pngs) == 4
    assert not (tmp_path / "diagnostics").exists()
    assert not any("_E_" in p.name for p in pngs)


def test_helical_figure_uses_phasor_language_not_vectors() -> None:
    fig = P.helical_figure(all_cases(), 300.0, ZMAX, "J")
    texts = [t.get_text() for t in fig.findobj(matplotlib.text.Text)]
    plt.close(fig)
    assert not any(r"\vec" in t for t in texts)
    assert any("phase plane" in t and "horizontal" in t for t in texts)


def test_captions_cover_paper_figures_only() -> None:
    text = P.figure_captions(all_cases(), [300.0, 3600.0], ZMAX)
    assert "not a physical rotation" in text
    for stem in ("abs_phase_300s", "cumulative_J_re_im_3600s", "helical_J_3d_300s", "capture_convergence"):
        assert stem in text
    assert "cumulative_E" not in text and "helical_E" not in text


def test_make_all_figures_cli(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("make_all_figures", PROJECT_ROOT / "scripts" / "make_all_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--periods", "300", "--skip-cim", "--output-dir", str(tmp_path)]) == 0
    assert (tmp_path / "capture_summary_300s.csv").read_text().count("\n") == 4
    assert (tmp_path / "figure_captions.md").exists()
    assert len(list(tmp_path.glob("*.pdf"))) == 4
