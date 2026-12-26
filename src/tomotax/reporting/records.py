from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from tomotax.evaluation.outcomes import RunOutcome
from tomotax.evaluation.statistics import group_runs
from tomotax.experiment.deployment import Deployment
from tomotax.paths import deployment_record_path, published_file, study_record_path
from tomotax.runtime.logs import stage, step
from tomotax.runtime.provenance import Provenance, current_provenance
from tomotax.runtime.storage import write_record
from tomotax.types import (
    DataIntegrityError,
    Dataset,
    FrozenRecord,
    LabelCount,
    PublishedFile,
    Study,
)


class StudyScope(FrozenRecord):
    study: Study
    dataset: Dataset | None
    labels: LabelCount | None

    def is_complete(self) -> bool:
        return self.dataset is None and self.labels is None


class StudyRecord(FrozenRecord):
    study: Study
    provenance: Provenance
    outcomes: tuple[RunOutcome, ...]


class DeploymentRecord(FrozenRecord):
    provenance: Provenance
    deployments: tuple[Deployment, ...]


class PublishedProvenance(FrozenRecord):
    study: Study
    measured: Provenance
    published: Provenance


@stage
def record_study(scope: StudyScope, outcomes: Sequence[RunOutcome]) -> None:
    if scope.is_complete():
        record = StudyRecord(
            study=scope.study, provenance=current_provenance(), outcomes=tuple(outcomes)
        )
        write_record(study_record_path(scope.study), record)


@stage
def record_deployments(deployments: Sequence[Deployment]) -> None:
    record = DeploymentRecord(provenance=current_provenance(), deployments=tuple(deployments))
    write_record(deployment_record_path(), record)


@step
def _stored[Record: FrozenRecord](path: Path, model: type[Record], study: Study) -> Record:
    if not path.is_file():
        raise DataIntegrityError(
            f"{path} is missing. Run the whole {study} study, without filters, before its results"
        )
    try:
        return model.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise DataIntegrityError(
            f"{path} is unreadable. Run the {study} study again: {error}"
        ) from error


def _check_same_origin(expected: Provenance, found: Provenance, path: Path) -> None:
    pairs = (
        (expected.code, found.code),
        (expected.study_config, found.study_config),
        (expected.device, found.device),
        (expected.tree_threads, found.tree_threads),
    )
    for first, second in pairs:
        if first != second:
            raise DataIntegrityError(
                f"{path} was measured with {second} and other results with {first}. "
                + "Code, study configuration, device and tree threads must be the same"
            )


@step
def load_studies(studies: Sequence[Study]) -> tuple[StudyRecord, ...]:
    records = tuple(_stored(study_record_path(study), StudyRecord, study) for study in studies)
    for study, record in zip(studies, records, strict=True):
        if record.study != study:
            raise DataIntegrityError(f"Expected {study} but found a record for {record.study}")
        _check_same_origin(
            records[0].provenance, record.provenance, study_record_path(record.study)
        )
        _ = group_runs(record.outcomes)
    current = current_provenance()
    if records and records[0].provenance.code != current.code:
        raise DataIntegrityError("Restore the measurement code or rerun the selected studies")
    if records and records[0].provenance.study_config != current.study_config:
        raise DataIntegrityError("Restore the measured study configuration before reporting")
    return records


@step
def load_deployments(expected: Provenance) -> tuple[Deployment, ...]:
    path = deployment_record_path()
    record = _stored(path, DeploymentRecord, Study.DETECTION)
    _check_same_origin(expected, record.provenance, path)
    return record.deployments


@step
def check_other_publications(records: Sequence[StudyRecord]) -> None:
    chosen = {record.study for record in records}
    for study in Study:
        path = published_file(study, PublishedFile.PROVENANCE)
        if study not in chosen and path.is_file():
            published = _stored(path, PublishedProvenance, study)
            _check_same_origin(records[0].provenance, published.measured, path)


@step
def record_publication(record: StudyRecord) -> None:
    found = PublishedProvenance(
        study=record.study, measured=record.provenance, published=current_provenance()
    )
    write_record(published_file(record.study, PublishedFile.PROVENANCE), found)
