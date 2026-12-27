import csv
from collections.abc import Mapping
from pathlib import Path

import pytest

from tests.support.outcomes import COMPARED, small_study
from tests.support.records import planned_outcomes, reporting_plan, store, store_deployments
from tomotax.config import study_config
from tomotax.paths import published_file, published_folder
from tomotax.reporting import results
from tomotax.reporting.results import publish_results
from tomotax.types import (
    DataIntegrityError,
    FigureBytes,
    FigureName,
    FigureOutput,
    PublishedFile,
    Study,
    TableText,
)

PLANNED = (Study.COMPONENTS, Study.LABEL_SHIFT, Study.TAXONOMIES, Study.PREVALENCE)


def _files(study: Study) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in published_folder(study).iterdir()}


def test_every_study_is_published_and_stale_tables_are_removed() -> None:
    reporting_plan()
    store(Study.DETECTION, small_study())
    store_deployments()
    store(Study.ROBUSTNESS, planned_outcomes(Study.ROBUSTNESS))
    for study in PLANNED:
        store(study, planned_outcomes(study))
    publish_results(None)
    detection, robustness = _files(Study.DETECTION), _files(Study.ROBUSTNESS)
    assert {PublishedFile.DEPLOYMENT, "gains_by_cell_standard.tex"} <= set(detection)
    for study in (Study.DETECTION, Study.PREVALENCE):
        assert {PublishedFile.CLASS_EFFECTS, PublishedFile.CLASS_EFFECTS_LATEX} <= set(
            _files(study)
        )
    assert PublishedFile.CLASS_EFFECTS not in robustness
    rows = list(csv.DictReader(detection[PublishedFile.CLASS_EFFECTS].decode().splitlines()))
    assert len(rows) == 2 * (len(COMPARED) - 1) * 3
    first = rows[:3]
    assert {row["class_role"] for row in first} == {"benign", "critical", "other_attack"}
    assert sum(float(row["macro_f1_contribution"]) for row in first) == pytest.approx(0.015)
    assert b"omit one class term" in detection[PublishedFile.CLASS_EFFECTS_LATEX]
    assert {
        PublishedFile.DEFENSE,
        PublishedFile.CONDITION_CHANGES,
        f"{FigureName.ATTACKS}_ton_iot.tex",
        f"{FigureName.CONDITIONS}.tex",
        "gains_by_cell_8_peers.tex",
    } <= set(robustness)
    published_file(Study.DETECTION, PublishedFile.DEFENSE).write_text("stale", encoding="utf-8")
    publish_results(Study.DETECTION)
    assert _files(Study.DETECTION) == detection
    note = published_folder(Study.DETECTION) / "notes.tex"
    note.write_bytes(b"keep")
    publish_results(Study.DETECTION)
    assert note.read_bytes() == b"keep"


def test_losing_rows_stay_in_the_tables() -> None:
    reporting_plan()
    store(Study.DETECTION, small_study())
    store_deployments()
    publish_results(Study.DETECTION)
    text = published_file(Study.DETECTION, PublishedFile.OVERVIEW).read_text("utf-8")
    assert [row["method"] for row in csv.DictReader(text.splitlines())] == list(COMPARED)


def test_results_need_every_study() -> None:
    reporting_plan()
    store(Study.DETECTION, small_study())
    with pytest.raises(DataIntegrityError, match="is missing"):
        publish_results(None)


@pytest.mark.parametrize("study", PLANNED)
def test_the_planned_units_of_a_study_can_be_published(study: Study) -> None:
    outcomes = planned_outcomes(study)
    store(study, outcomes)
    publish_results(study)
    text = published_file(study, PublishedFile.OVERVIEW).read_text("utf-8")
    rows = list(csv.DictReader(text.splitlines()))
    assert {row["condition"] for row in rows} == {item.condition for item in outcomes}
    assert {row["method"] for row in rows} == set(study_config().studies[study].methods)


@pytest.mark.parametrize(
    "target", [PublishedFile.RUNS, PublishedFile.PROVENANCE, PublishedFile.SUMMARY_LATEX]
)
def test_partial_republication_rejects_edited_or_incomplete_neighbors(
    target: PublishedFile,
) -> None:
    reporting_plan()
    store(Study.DETECTION, small_study())
    store_deployments()
    store(Study.COMPONENTS, planned_outcomes(Study.COMPONENTS))
    publish_results(Study.DETECTION)
    path = published_file(Study.DETECTION, target)
    if target is PublishedFile.RUNS:
        path.write_bytes(b"edited")
    else:
        path.unlink()
    with pytest.raises(DataIntegrityError, match=r"Publication changed|Incomplete publication"):
        publish_results(Study.COMPONENTS)
    assert not published_folder(Study.COMPONENTS).exists()
    publish_results(Study.DETECTION)
    publish_results(Study.COMPONENTS)


def test_vector_files_are_checked_before_publishing_another_study(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def render(drawings: Mapping[Path, TableText], output: FigureOutput) -> dict[Path, FigureBytes]:
        assert output is FigureOutput.VECTOR
        return {
            path.with_suffix(ext): FigureBytes(b"figure")
            for path in drawings
            for ext in (".pdf", ".svg")
        }

    monkeypatch.setattr(results, "render_figures", render)
    reporting_plan()
    store(Study.DETECTION, small_study())
    store_deployments()
    store(Study.COMPONENTS, planned_outcomes(Study.COMPONENTS))
    publish_results(Study.DETECTION, FigureOutput.VECTOR)
    for ext in (".pdf", ".svg"):
        path = published_folder(Study.DETECTION) / f"gains_by_cell_standard{ext}"
        assert path.read_bytes() == b"figure"
        path.write_bytes(b"modified")
        with pytest.raises(DataIntegrityError, match="Publication changed"):
            publish_results(Study.COMPONENTS)
        path.write_bytes(b"figure")
