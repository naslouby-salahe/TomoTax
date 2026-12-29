import csv
from pathlib import Path

import numpy as np
import pytest

from tests.support.outcomes import COMPARED, SAMPLE, small_study
from tests.support.records import planned_outcomes, reporting_plan, store, store_deployments
from tests.support.workspace import change_runtime, change_study
from tomotax.config import study_config
from tomotax.evaluation.metrics import ClassRoles, RunOutcome, collect_evidence, measure_detection
from tomotax.evaluation.predictions import ScoreTrace, store_scores
from tomotax.experiment.runs import UnitInputs
from tomotax.experiment.units import study_units
from tomotax.paths import published_file, published_folder
from tomotax.reporting.records import PublishedProvenance
from tomotax.reporting.results import publish_results
from tomotax.runtime.storage import current_provenance, fingerprint, publication_lock, write_record
from tomotax.types import (
    ClassIndex,
    ClassName,
    DataIntegrityError,
    Dataset,
    FigureName,
    FileName,
    PublishedFile,
    Study,
)

PLANNED = (Study.COMPONENTS, Study.LABEL_SHIFT, Study.TAXONOMIES, Study.PREVALENCE)


def test_published_rankings_come_from_validated_archives() -> None:
    study = Study.COMPONENTS
    change_study("studies", study, "conditions", value={"ton_iot": ["standard"]})
    change_study("experiments", "seeds", "development", value=[0, 1])
    outcomes = planned_outcomes(study)
    units = study_units(study, None, None)
    origin = current_provenance()
    names = tuple(map(ClassName, ("normal", "backdoor", "other")))
    measured: list[RunOutcome] = []
    for unit, outcome in zip(units, outcomes, strict=True):
        if unit.layout.seed == 0:
            probabilities = [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]
        else:
            probabilities = [[0.1, 0.45, 0.45], [0.8, 0.1, 0.1], [0.8, 0.1, 0.1]]
        trace = ScoreTrace(
            SAMPLE, names, np.arange(6), np.array([0, 1, 2, 0, 1, 2]), np.array(probabilities * 2)
        )
        roles = ClassRoles(ClassIndex(0), (ClassIndex(1),))
        evidence = collect_evidence(trace.probabilities, trace.classes, roles, names)
        inputs = UnitInputs(
            unit=unit,
            data=SAMPLE.data,
            code=origin.code,
            settings=study_config(),
            device=origin.device,
            tree_threads=origin.tree_threads,
        )
        measured.append(
            outcome.model_copy(
                update={
                    "score": store_scores(fingerprint(inputs), trace),
                    "evidence": evidence,
                    "detection": measure_detection(evidence),
                }
            )
        )
    store(study, measured)
    publish_results(study)
    table = published_file(published_folder(study), PublishedFile.RANKING).read_text("utf-8")
    rows = list(csv.DictReader(table.splitlines()))
    assert len(rows) == 4 * len(measured)
    malware = [row for row in rows if row["rank_target"] == "malicious versus benign"]
    assert {row["roc_auc"] for row in malware} == {"0.0", "1.0"}
    assert {row["score_digest"] for row in rows} == {
        item.score.content for item in measured if item.score is not None
    }
    points = published_file(published_folder(study), PublishedFile.OPERATING_POINTS).read_text(
        "utf-8"
    )
    operating = list(csv.DictReader(points.splitlines()))
    assert len(operating) == len(measured) * 3
    assert {row["threshold"] for row in operating} == {"0.1", "0.5", "0.9"}
    points = published_file(published_folder(study), PublishedFile.RANK_CURVES).read_text("utf-8")
    grids = list(csv.DictReader(points.splitlines()))
    assert len(grids) == len(measured) * 101
    assert {row["curve_kind"] for row in grids} == {"roc", "precision_recall_envelope"}
    assert {row["seeds"] for row in grids} == {"2"}
    midpoint = [
        row
        for row in grids
        if row["method"] == "tomotax" and row["curve_kind"] == "roc" and row["curve_x"] == "0.5"
    ]
    assert len(midpoint) == 1
    assert float(midpoint[0]["curve_y"]) == 0.5
    files = _files(study)
    assert {"ranking_roc_standard_10.pdf", "ranking_precision_recall_standard_10.svg"} <= set(files)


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
    neighbor = published_file(published_folder(Study.ROBUSTNESS), PublishedFile.RUNS)
    neighbor.parent.mkdir()
    neighbor.touch()
    published_file(published_folder(Study.DETECTION), PublishedFile.DEFENSE).write_text(
        "stale", encoding="utf-8"
    )
    publish_results(Study.DETECTION)
    assert _files(Study.DETECTION) == detection
    assert neighbor.is_file()


def test_losing_rows_stay_in_the_tables() -> None:
    reporting_plan()
    _publish_detection()
    text = published_file(published_folder(Study.DETECTION), PublishedFile.OVERVIEW).read_text(
        "utf-8"
    )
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
    text = published_file(published_folder(study), PublishedFile.OVERVIEW).read_text("utf-8")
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


def test_development_measurements_cannot_replace_publication_results() -> None:
    reporting_plan()
    _publish_detection()
    before = _files(Study.DETECTION)
    change_runtime("fingerprints", value="bypass")
    store(Study.DETECTION, small_study())
    store_deployments()
    change_runtime("fingerprints", value="strict")
    with pytest.raises(DataIntegrityError, match="measured without strict fingerprints"):
        publish_results(Study.DETECTION)
    assert _files(Study.DETECTION) == before


def test_publishing_in_development_mode_preserves_existing_results() -> None:
    reporting_plan()
    _publish_detection()
    before = _files(Study.DETECTION)
    change_runtime("fingerprints", value="bypass")
    with pytest.raises(DataIntegrityError, match="Publishing requires strict fingerprints"):
        publish_results(Study.DETECTION)
    assert _files(Study.DETECTION) == before


def _register_artifact(name: FileName) -> None:
    provenance = published_file(published_folder(Study.DETECTION), PublishedFile.PROVENANCE)
    record = PublishedProvenance.model_validate_json(provenance.read_bytes())
    write_record(provenance, record.model_copy(update={"artifacts": (*record.artifacts, name)}))


def _write_notes() -> Path:
    notes = published_folder(Study.DETECTION) / "notes.txt"
    notes.write_text("keep", encoding="utf-8")
    return notes


def test_publishing_keeps_unmanaged_files_and_removes_retired_figures() -> None:
    reporting_plan()
    _publish_detection()
    notes = _write_notes()
    retired_figure = published_folder(Study.DETECTION) / "gains_by_cell_retired.svg"
    retired_figure.write_text("old", encoding="utf-8")
    _register_artifact(FileName(retired_figure.name))
    publish_results(Study.DETECTION)
    assert notes.read_text("utf-8") == "keep"
    assert not retired_figure.exists()


def test_failed_figure_write_does_not_damage_existing_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reporting_plan()
    _publish_detection()
    _ = _write_notes()
    before = _files(Study.DETECTION)

    def fail(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("tomotax.reporting.results.write_figure", fail)
    with pytest.raises(OSError, match="disk full"):
        publish_results(Study.DETECTION)
    assert _files(Study.DETECTION) == before


def test_overlapping_publishers_cannot_replace_results() -> None:
    reporting_plan()
    _publish_detection()
    before = _files(Study.DETECTION)
    with publication_lock(), pytest.raises(DataIntegrityError, match="already in progress"):
        publish_results(Study.DETECTION)
    assert _files(Study.DETECTION) == before


def test_invalid_prior_inventory_cannot_remove_unmanaged_files() -> None:
    reporting_plan()
    _publish_detection()
    notes = _write_notes()
    _register_artifact(FileName(notes.name))
    before = _files(Study.DETECTION)
    with pytest.raises(DataIntegrityError, match="Invalid publication artifact name"):
        publish_results(Study.DETECTION)
    assert _files(Study.DETECTION) == before


def test_inventory_free_provenance_is_upgraded_without_removing_notes() -> None:
    reporting_plan()
    _publish_detection()
    notes = _write_notes()
    provenance = published_file(published_folder(Study.DETECTION), PublishedFile.PROVENANCE)
    record = PublishedProvenance.model_validate_json(provenance.read_bytes())
    provenance.write_text(
        record.model_dump_json(exclude={"artifacts", "seed_group", "seeds"}), encoding="utf-8"
    )
    publish_results(Study.DETECTION)
    restored = PublishedProvenance.model_validate_json(provenance.read_bytes())
    assert restored.artifacts
    assert restored.seed_group == study_config().experiments.seed_group
    assert restored.seeds == study_config().experiments.chosen_seeds()
    assert notes.read_text("utf-8") == "keep"
