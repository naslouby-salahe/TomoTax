import csv

import pytest

from tests.support.outcomes import ATTACKED, COMPARED, outcome, small_study
from tests.support.records import store, store_deployments
from tomotax.config import study_config
from tomotax.experiment.studies import study_units
from tomotax.paths import published_file, published_folder
from tomotax.reporting.results import publish_results
from tomotax.types import Condition, DataIntegrityError, FigureName, PublishedFile, Study

PLANNED = (Study.COMPONENTS, Study.LABEL_SHIFT, Study.TAXONOMIES, Study.PREVALENCE)


def _files(study: Study) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in published_folder(study).iterdir()}


def test_every_study_is_published_and_unknown_files_are_removed() -> None:
    store(Study.DETECTION, small_study())
    store_deployments()
    store(Study.ROBUSTNESS, small_study((Condition.STANDARD, "8 peers", ATTACKED)))
    for study in PLANNED:
        store(study, small_study())
    publish_results(None)
    detection, robustness = _files(Study.DETECTION), _files(Study.ROBUSTNESS)
    assert {PublishedFile.DEPLOYMENT, "gains_by_cell_standard.tex"} <= set(detection)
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


def test_losing_rows_stay_in_the_tables() -> None:
    store(Study.DETECTION, small_study())
    store_deployments()
    publish_results(Study.DETECTION)
    text = published_file(Study.DETECTION, PublishedFile.OVERVIEW).read_text("utf-8")
    assert [row["method"] for row in csv.DictReader(text.splitlines())] == list(COMPARED)


def test_results_need_every_study() -> None:
    store(Study.DETECTION, small_study())
    with pytest.raises(DataIntegrityError, match="is missing"):
        publish_results(None)


@pytest.mark.parametrize("study", PLANNED)
def test_the_planned_units_of_a_study_can_be_published(study: Study) -> None:
    outcomes = [
        outcome(unit.layout.seed, 0.5 + 0.01 * unit.layout.seed, unit.layout.labels).model_copy(
            update={
                "dataset": unit.layout.dataset,
                "condition": unit.condition(),
                "method": unit.method,
            }
        )
        for unit in study_units(study, None, None)
    ]
    store(study, outcomes)
    publish_results(study)
    text = published_file(study, PublishedFile.OVERVIEW).read_text("utf-8")
    rows = list(csv.DictReader(text.splitlines()))
    assert {row["condition"] for row in rows} == {item.condition for item in outcomes}
    assert {row["method"] for row in rows} == set(study_config().studies[study].methods)
