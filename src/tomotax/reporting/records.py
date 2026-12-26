from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from pydantic import ValidationError

from tomotax.config import study_config
from tomotax.datasets.sites import SiteLayout
from tomotax.evaluation.metrics import ClassSupport
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.evaluation.statistics import Cell, Treatment, group_runs
from tomotax.experiment.deployment import Deployment, deployment_units
from tomotax.experiment.studies import robustness_units, study_units
from tomotax.paths import (
    deployment_record_path,
    publication_files,
    published_file,
    study_record_path,
)
from tomotax.runtime.logs import stage, step
from tomotax.runtime.provenance import Provenance, current_provenance
from tomotax.runtime.storage import fingerprint, sources_fingerprint, write_record
from tomotax.types import (
    DataIntegrityError,
    Dataset,
    FileDigest,
    FileName,
    FrozenRecord,
    LabelCount,
    PublishedFile,
    SampleIdentity,
    Seed,
    Study,
)


class StudyScope(FrozenRecord):
    study: Study
    dataset: Dataset | None
    labels: LabelCount | None

    def is_complete(self) -> bool:
        return self.dataset is None and self.labels is None


class MeasuredSplit(FrozenRecord):
    layout: SiteLayout
    sample: SampleIdentity
    support: ClassSupport


def _consistent_splits(entries: Sequence[MeasuredSplit]) -> tuple[MeasuredSplit, ...]:
    data: dict[Dataset, FileDigest] = {}
    splits: dict[FileDigest, MeasuredSplit] = {}
    for entry in entries:
        layout, sample = entry.layout, entry.sample
        if data.setdefault(layout.dataset, sample.data) != sample.data:
            raise DataIntegrityError(f"Inconsistent data for {layout.dataset}")
        first = splits.setdefault(fingerprint(layout), entry)
        if first.sample.partition != sample.partition:
            raise DataIntegrityError(f"Inconsistent partition for {layout}")
        if first.support != entry.support:
            raise DataIntegrityError(f"Inconsistent test class support for {layout}")
    return tuple(splits.values())


class StudyRecord(FrozenRecord):
    study: Study
    provenance: Provenance
    outcomes: tuple[RunOutcome, ...]

    @cached_property
    def splits(self) -> tuple[MeasuredSplit, ...]:
        return _check_inventory(self)

    @cached_property
    def deployments(self) -> tuple[Deployment, ...]:
        return load_deployments(self.provenance) if self.study is Study.DETECTION else ()


class DeploymentRecord(FrozenRecord):
    provenance: Provenance
    deployments: tuple[Deployment, ...]


class PublishedProvenance(FrozenRecord):
    artifacts: FileDigest
    study: Study
    measured: Provenance
    published: Provenance
    splits: tuple[MeasuredSplit, ...]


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


@dataclass(frozen=True, slots=True)
class RunKey:
    cell: Cell
    treatment: Treatment
    seed: Seed


def _check_inventory(record: StudyRecord) -> tuple[MeasuredSplit, ...]:
    study = record.study
    units = robustness_units(None) if study is Study.ROBUSTNESS else study_units(study, None, None)
    planned = {
        RunKey(
            Cell(unit.layout.dataset, unit.layout.labels),
            Treatment(unit.method, unit.condition()),
            unit.layout.seed,
        ): unit.layout
        for unit in units
    }
    if len(planned) != len(units):
        raise DataIntegrityError(f"Duplicate planned runs in {study}")
    _ = group_runs(record.outcomes)
    entries: list[MeasuredSplit] = []
    for row in record.outcomes:
        key = RunKey(Cell(row.dataset, row.labels), Treatment(row.method, row.condition), row.seed)
        layout = planned.pop(key, None)
        if layout is None:
            raise DataIntegrityError(f"Unexpected run in {study}: {key}")
        if row.evidence.bin_count != study_config().experiments.confidence_bins:
            raise DataIntegrityError(
                f"Calibration bin count differs from the protocol for {layout}"
            )
        entries.append(
            MeasuredSplit(layout=layout, sample=row.sample, support=row.evidence.support())
        )
    if planned:
        raise DataIntegrityError(
            f"Missing planned runs in {study}: {len(planned)}, e.g. {min(planned, key=str)}"
        )
    return _consistent_splits(entries)


@step
def load_studies(studies: Sequence[Study]) -> tuple[StudyRecord, ...]:
    records = tuple(_stored(study_record_path(study), StudyRecord, study) for study in studies)
    for study, record in zip(studies, records, strict=True):
        if record.study != study:
            raise DataIntegrityError(f"Expected {study} but found a record for {record.study}")
        _check_same_origin(
            records[0].provenance, record.provenance, study_record_path(record.study)
        )

    current = current_provenance()
    if records and records[0].provenance.code != current.code:
        raise DataIntegrityError("Restore the measurement code or rerun the selected studies")
    if records and records[0].provenance.study_config != current.study_config:
        raise DataIntegrityError("Restore the measured study configuration before reporting")
    _ = _consistent_splits([split for record in records for split in record.splits])
    return records


@step
def load_deployments(expected: Provenance) -> tuple[Deployment, ...]:
    path = deployment_record_path()
    record = _stored(path, DeploymentRecord, Study.DETECTION)
    _check_same_origin(expected, record.provenance, path)
    planned = {Cell(unit.layout.dataset, unit.layout.labels) for unit in deployment_units()}
    found = {Cell(row.dataset, row.labels) for row in record.deployments}
    if found != planned or len(found) != len(record.deployments):
        raise DataIntegrityError(f"Invalid deployment inventory in {path}")
    return record.deployments


def _published_splits(record: StudyRecord) -> tuple[MeasuredSplit, ...]:
    if record.study is not Study.DETECTION:
        return record.splits
    layouts = {
        Cell(unit.layout.dataset, unit.layout.labels): unit.layout for unit in deployment_units()
    }
    entries = [
        MeasuredSplit(
            layout=layouts[Cell(row.dataset, row.labels)], sample=row.sample, support=row.support
        )
        for row in record.deployments
    ]
    return _consistent_splits((*record.splits, *entries))


def _artifact_digest(study: Study) -> FileDigest:
    files = publication_files(study)
    if published_file(study, PublishedFile.OVERVIEW) not in files or any(
        path.is_symlink() for path in files
    ):
        raise DataIntegrityError(f"Incomplete publication for {study}")
    return sources_fingerprint({FileName(path.name): path for path in files})


@step
def check_other_publications(records: Sequence[StudyRecord]) -> None:
    chosen = {record.study for record in records}
    entries = [split for record in records for split in _published_splits(record)]
    for study in Study:
        path = published_file(study, PublishedFile.PROVENANCE)
        if study in chosen:
            continue
        if path.is_file():
            published = _stored(path, PublishedProvenance, study)
            _check_same_origin(records[0].provenance, published.measured, path)
            if published.study != study or published.artifacts != _artifact_digest(study):
                raise DataIntegrityError(f"Publication changed for {study}. Regenerate its results")
            entries.extend(published.splits)
        elif publication_files(study):
            raise DataIntegrityError(f"Incomplete publication for {study}. Regenerate its results")
    _ = _consistent_splits(entries)


@step
def record_publication(record: StudyRecord) -> None:
    found = PublishedProvenance(
        artifacts=_artifact_digest(record.study),
        study=record.study,
        measured=record.provenance,
        published=current_provenance(),
        splits=_published_splits(record),
    )
    write_record(published_file(record.study, PublishedFile.PROVENANCE), found)
