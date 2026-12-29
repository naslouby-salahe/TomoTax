import csv

import pytest

from tests.support.outcomes import COMPARED, small_study
from tests.support.records import planned_outcomes, reporting_plan, store, store_deployments
from tests.support.workspace import change_runtime, change_study
from tomotax.config import study_config
from tomotax.paths import published_file, published_folder
from tomotax.reporting.records import PublishedProvenance
from tomotax.reporting.results import publish_results
from tomotax.types import (
    DataIntegrityError,
    Dataset,
    FigureName,
    FingerprintMode,
    PublishedFile,
    Study,
)

PLANNED = (Study.COMPONENTS, Study.LABEL_SHIFT, Study.TAXONOMIES, Study.PREVALENCE)


def _files(study: Study) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in published_folder(study).iterdir()}


def _publish_detection() -> None:
    store(Study.DETECTION, small_study())
    store_deployments()
    publish_results(Study.DETECTION)


def _cover_one_condition() -> None:
    for study in PLANNED:
        condition, *_ = study_config().studies[study].conditions[Dataset.TON_IOT]
        change_study("studies", study, "conditions", value={"ton_iot": [condition]})


def test_every_study_is_published_with_its_own_tables() -> None:
    reporting_plan()
    _cover_one_condition()
    store(Study.DETECTION, small_study())
    store_deployments()
    store(Study.ROBUSTNESS, planned_outcomes(Study.ROBUSTNESS))
    for study in PLANNED:
        store(study, planned_outcomes(study))
    publish_results(None)
    detection, robustness = _files(Study.DETECTION), _files(Study.ROBUSTNESS)
    assert {PublishedFile.DEPLOYMENT, "gains_by_cell_standard.pdf"} <= set(detection)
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
        f"{FigureName.ATTACKS}_ton_iot.svg",
        f"{FigureName.CONDITIONS}.pdf",
        "gains_by_cell_8_peers.pdf",
    } <= set(robustness)


def test_publishing_again_removes_stale_files_and_leaves_other_studies_alone() -> None:
    reporting_plan()
    _publish_detection()
    detection = _files(Study.DETECTION)
    neighbor = published_file(Study.ROBUSTNESS, PublishedFile.RUNS)
    neighbor.parent.mkdir()
    neighbor.touch()
    published_file(Study.DETECTION, PublishedFile.DEFENSE).write_text("stale", encoding="utf-8")
    publish_results(Study.DETECTION)
    assert _files(Study.DETECTION) == detection
    assert neighbor.is_file()


def test_losing_rows_stay_in_the_tables() -> None:
    reporting_plan()
    _publish_detection()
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


def test_a_rejected_record_leaves_the_earlier_results_in_place() -> None:
    reporting_plan()
    _publish_detection()
    before = _files(Study.DETECTION)
    store(Study.DETECTION, small_study()[:-1])
    with pytest.raises(DataIntegrityError):
        publish_results(Study.DETECTION)
    assert _files(Study.DETECTION) == before


def test_results_of_a_development_run_say_so() -> None:
    reporting_plan()
    change_runtime("fingerprints", value="bypass")
    _publish_detection()
    path = published_file(Study.DETECTION, PublishedFile.PROVENANCE)
    record = PublishedProvenance.model_validate_json(path.read_bytes())
    assert record.measured.fingerprints is record.published.fingerprints is FingerprintMode.BYPASS
