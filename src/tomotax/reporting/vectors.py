import asyncio
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from tomotax.paths import chart_source, vector_path
from tomotax.runtime.logs import step
from tomotax.runtime.storage import write_text
from tomotax.types import (
    ConfigurationError,
    DataIntegrityError,
    FigureBytes,
    FigureOutput,
    FigureTool,
    TableText,
    TexAccess,
    TextEncoding,
    VectorFormat,
)


def _document(drawing: TableText) -> TableText:
    return TableText(
        r"""\pdfinfoomitdate=1
\pdftrailerid{}
\documentclass[border=2pt]{standalone}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\begin{document}
"""
        + drawing
        + r"\end{document}"
    )


async def _execute(tool: FigureTool, source: Path, *options: TableText) -> FigureBytes:
    program = shutil.which(tool)
    if program is None:
        raise ConfigurationError(f"Install {tool} for vector figures")
    process = await asyncio.create_subprocess_exec(
        Path(program).absolute(),
        *options,
        cwd=source.parent,
        env={**os.environ, **dict.fromkeys(TexAccess, "p")},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    output, errors = await process.communicate()
    if process.returncode:
        details = (errors or output).decode(TextEncoding.UTF8, errors="replace")
        raise DataIntegrityError(f"{tool} failed: {details}")
    return FigureBytes(output)


async def _render(source: Path, drawing: TableText) -> dict[Path, FigureBytes]:
    with TemporaryDirectory() as directory:
        document = chart_source(Path(directory))
        pdf = vector_path(document, VectorFormat.PDF)
        write_text(document, _document(drawing))
        _ = await _execute(
            FigureTool.LATEX,
            document,
            TableText("-no-shell-escape"),
            TableText("-halt-on-error"),
            TableText("-interaction=nonstopmode"),
            TableText(document.name),
        )
        svg = await _execute(
            FigureTool.CAIRO, pdf, TableText("-svg"), TableText(pdf.name), TableText("-")
        )
        return {
            vector_path(source, VectorFormat.PDF): FigureBytes(pdf.read_bytes()),
            vector_path(source, VectorFormat.SVG): svg,
        }


@step
def render_figures(
    drawings: Mapping[Path, TableText], output: FigureOutput
) -> dict[Path, FigureBytes]:
    rendered: dict[Path, FigureBytes] = {}
    if output is FigureOutput.VECTOR:
        for source, drawing in drawings.items():
            rendered.update(asyncio.run(_render(source, drawing)))
    return rendered
