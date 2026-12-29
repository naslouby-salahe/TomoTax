from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from pydantic import ValidationError

from tomotax.config import study_config
from tomotax.datasets.sites import SiteLayout
from tomotax.evaluation.metrics import ClassSupport, RunOutcome
from tomotax.evaluation.predictions import load_scores
from tomotax.evaluation.statistics import Cell, Treatment, group_runs
from tomotax.experiment.deployment import Deployment, deployment_units
from tomotax.experiment.runs import UnitInputs
from tomotax.experiment.units import WorkUnit, study_units
from tomotax.paths import (
    deployment_record_path,
    study_record_path,
)
from tomotax.runtime.logs import stage, step
from tomotax.runtime.storage import (
    Provenance,
    current_provenance,
    fingerprint,
    write_record,
)
from tomotax.types import (
    DataIntegrityError,
    Dataset,
    FileDigest,
    FileName,
    FingerprintMode,
    FrozenRecord,
    LabelCount,
    SampleIdentity,
    Seed,
    SeedGroup,
    Study,
    TestExclusions,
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
        return _consistent_splits(_check_inventory(self))

    @cached_property
    def deployments(self) -> tuple[Deployment, ...]:
        if self.study is not Study.DETECTION:
            return ()
        found = load_deployments(self.provenance)
        layouts = {
            Cell(unit.layout.dataset, unit.layout.labels): unit.layout
            for unit in deployment_units()
        }
        deployed = [
            MeasuredSplit(
                layout=layouts[Cell(row.dataset, row.labels)],
                sample=row.sample,
                support=row.support,
            )
            for row in found
        ]
        _ = _consistent_splits([*self.splits, *deployed])
        return found


class DeploymentRecord(FrozenRecord):
    provenance: Provenance
    deployments: tuple[Deployment, ...]


class PublicationOrigin(FrozenRecord):
    study: Study
    measured: Provenance
    published: Provenance
    splits: tuple[MeasuredSplit, ...]


class PublishedProvenance(PublicationOrigin):
    artifacts: tuple[FileName, ...]
    seed_group: SeedGroup
    seeds: tuple[Seed, ...]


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
        (expected.fingerprints, found.fingerprints),
        (expected.code, found.code),
        (expected.study_config, found.study_config),
        (expected.device, found.device),
        (expected.tree_threads, found.tree_threads),
    )
    for first, second in pairs:
        if first != second:
            raise DataIntegrityError(
                f"{path} was measured with {second} and other results with {first}. "
                + "Fingerprint mode, code, study configuration, device and threads "
                + "must be the same"
            )


@dataclass(frozen=True, slots=True)
class RunKey:
    cell: Cell
    treatment: Treatment
    seed: Seed


def _check_score(row: RunOutcome, unit: WorkUnit, provenance: Provenance) -> None:
    if row.score is None:
        if study_config().experiments.seed_group is SeedGroup.CONFIRMATION:
            raise DataIntegrityError("A confirmation outcome needs a score archive")
        return
    expected = fingerprint(
        UnitInputs(
            unit=unit,
            data=row.sample.data,
            code=provenance.code,
            settings=study_config(),
            device=provenance.device,
            tree_threads=provenance.tree_threads,
        )
    )
    if row.score.unit != expected:
        raise DataIntegrityError(f"Score unit differs for {unit.layout}")
    _ = load_scores(row.score, row)


def _check_score_rows(
    seen: dict[FileDigest, FileDigest | None], layout: SiteLayout, row: RunOutcome
) -> None:
    key = fingerprint(layout)
    rows = None if row.score is None else row.score.rows
    if key in seen and seen[key] != rows:
        raise DataIntegrityError(f"Inconsistent score row order for {layout}")
    seen[key] = rows


def _check_exclusions(
    seen: dict[FileDigest, TestExclusions], layout: SiteLayout, row: RunOutcome
) -> None:
    key = fingerprint(layout)
    if seen.setdefault(key, row.test_exclusions) != row.test_exclusions:
        raise DataIntegrityError(f"Inconsistent test exclusions for {layout}")


def _check_inventory(record: StudyRecord) -> list[MeasuredSplit]:
    study = record.study
    units = study_units(study, None, None)
    planned = {
        RunKey(
            Cell(unit.layout.dataset, unit.layout.labels),
            Treatment(unit.method, unit.condition()),
            unit.layout.seed,
        ): unit
        for unit in units
    }
    if len(planned) != len(units):
        raise DataIntegrityError(f"Duplicate planned runs in {study}")
    _ = group_runs(record.outcomes)
    entries: list[MeasuredSplit] = []
    scores: dict[FileDigest, FileDigest | None] = {}
    exclusions: dict[FileDigest, TestExclusions] = {}
    for row in record.outcomes:
        key = RunKey(Cell(row.dataset, row.labels), Treatment(row.method, row.condition), row.seed)
        unit = planned.pop(key, None)
        if unit is None:
            raise DataIntegrityError(f"Unexpected run in {study}: {key}")
        layout = unit.layout
        _check_score_rows(scores, layout, row)
        _check_exclusions(exclusions, layout, row)
        _check_score(row, unit, record.provenance)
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
    return entries


@step
def load_studies(studies: Sequence[Study]) -> tuple[StudyRecord, ...]:
    records = tuple(_stored(study_record_path(study), StudyRecord, study) for study in studies)
    for study, record in zip(studies, records, strict=True):
        if record.provenance.fingerprints is not FingerprintMode.STRICT:
            raise DataIntegrityError(f"{study} was measured without strict fingerprints")
        if record.study != study:
            raise DataIntegrityError(f"Expected {study} but found a record for {record.study}")
        _check_same_origin(
            records[0].provenance, record.provenance, study_record_path(record.study)
        )
    current = current_provenance()
    if current.fingerprints is not FingerprintMode.STRICT:
        raise DataIntegrityError("Publishing requires strict fingerprints")
    if records[0].provenance.code != current.code:
        raise DataIntegrityError("Restore the measurement code or rerun the selected studies")
    if records[0].provenance.study_config != current.study_config:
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
