import shutil
from pathlib import Path

import pytest

from tomotax.reporting.vectors import render_figures
from tomotax.types import ConfigurationError, FigureOutput, TableText

DRAWING = TableText(r"\begin{tikzpicture}\draw(0,0)--(1,1);\end{tikzpicture}")


def test_source_output_needs_no_external_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    drawings = {tmp_path / "example.tex": DRAWING}
    assert render_figures(drawings, FigureOutput.SOURCE) == {}
    with pytest.raises(ConfigurationError, match="pdflatex"):
        render_figures(drawings, FigureOutput.VECTOR)


@pytest.mark.skipif(
    not (shutil.which("pdflatex") and shutil.which("pdftocairo")),
    reason="Requires TeX Live and Poppler",
)
def test_vectors_are_rendered_from_the_same_drawing(tmp_path: Path) -> None:
    vectors = render_figures({tmp_path / "example.tex": DRAWING}, FigureOutput.VECTOR)
    assert vectors[tmp_path / "example.pdf"].startswith(b"%PDF-")
    assert b"<svg " in vectors[tmp_path / "example.svg"]
    assert not list(tmp_path.glob("example.*"))
