from dataclasses import dataclass
from functools import cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile

from tomotax.config import study_config
from tomotax.datasets.ciciot import load_ciciot
from tomotax.datasets.edge_iiot import load_edge_iiot
from tomotax.datasets.flows import FlowNames, FlowTable
from tomotax.datasets.nbaiot import load_nbaiot
from tomotax.datasets.ton_iot import load_ton_iot
from tomotax.paths import (
    loader_source_files,
    prepared_arrays_path,
    prepared_manifest_path,
    raw_files,
    raw_source,
)
from tomotax.runtime.logs import emit, stage, step
from tomotax.runtime.storage import (
    file_digest,
    fingerprint,
    sources_fingerprint,
    write_arrays,
    write_record,
)
from tomotax.types import (
    ArrayName,
    ByteCount,
    DataIntegrityError,
    Dataset,
    FailureDetail,
    FileDigest,
    FileMoment,
    FileName,
    FlowCount,
    FlowPart,
    FrozenRecord,
    LogEvent,
    LogField,
    LogLevel,
)


@dataclass(frozen=True, slots=True)
class SourceStamp:
    name: FileName
    size: ByteCount
    modified: FileMoment
    changed: FileMoment


class SourceContent(FrozenRecord):
    name: FileName
    digest: FileDigest


class PreparationInputs(FrozenRecord):
    sources: tuple[SourceContent, ...]
    settings: FileDigest
    code: FileDigest


class PreparedManifest(FrozenRecord):
    inputs: FileDigest
    arrays: FileDigest
    names: FlowNames
    vocabulary: FileDigest


def _source_stamp(path: Path) -> SourceStamp:
    status = path.stat()
    return SourceStamp(
        name=FileName(path.resolve().as_posix()),
        size=ByteCount(status.st_size),
        modified=FileMoment(status.st_mtime_ns),
        changed=FileMoment(status.st_ctime_ns),
    )


@cache
def _stable_digest(stamp: SourceStamp) -> FileDigest:
    path = Path(stamp.name)
    digest = file_digest(path)
    if _source_stamp(path) != stamp:
        raise DataIntegrityError(f"Raw source changed while hashing {path}")
    return digest


def _source_content(path: Path) -> SourceContent:
    return SourceContent(name=FileName(path.as_posix()), digest=_stable_digest(_source_stamp(path)))


@cache
def loader_digest(dataset: Dataset) -> FileDigest:
    return sources_fingerprint(loader_source_files(dataset))


@step
def current_inputs(dataset: Dataset) -> FileDigest:
    files = raw_files(dataset)
    missing = [path.as_posix() for path in files if not path.is_file()]
    if missing or not files:
        raise DataIntegrityError(f"Raw data are missing: {missing or raw_source(dataset)}")
    return fingerprint(
        PreparationInputs(
            sources=tuple(map(_source_content, files)),
            settings=fingerprint(study_config().datasets[dataset]),
            code=loader_digest(dataset),
        )
    )


def _read_table(dataset: Dataset, manifest: PreparedManifest) -> FlowTable:
    path = prepared_arrays_path(dataset)
    if fingerprint(manifest.names) != manifest.vocabulary or file_digest(path) != manifest.arrays:
        raise DataIntegrityError(f"{path} does not match its manifest")
    with path.open("rb") as handle, NpzFile(handle, allow_pickle=False) as archive:
        return FlowTable(
            names=manifest.names,
            measures=np.asarray(archive[FlowPart.MEASURES], dtype=np.float32),
            categories=np.asarray(archive[FlowPart.CATEGORIES], dtype=np.int64),
            classes=np.asarray(archive[FlowPart.CLASSES], dtype=np.int64),
            origins=np.asarray(archive[FlowPart.ORIGINS], dtype=np.int64),
        )


def _stored_table(dataset: Dataset, inputs: FileDigest) -> FlowTable | None:
    path = prepared_manifest_path(dataset)
    if not path.is_file():
        return None
    try:
        manifest = PreparedManifest.model_validate_json(path.read_bytes())
        return _read_table(dataset, manifest) if manifest.inputs == inputs else None
    except (OSError, ValueError, KeyError, BadZipFile, DataIntegrityError) as error:
        detail = FailureDetail(f"{path}: {type(error).__name__}: {error}")
        fields = {LogField.DATASET: dataset, LogField.DETAIL: detail}
        emit(LogLevel.WARNING, LogEvent.PREPARED_DATA_UNREADABLE, fields)
        return None


def _load(dataset: Dataset) -> FlowTable:
    match dataset:
        case Dataset.TON_IOT:
            table = load_ton_iot()
        case Dataset.CICIOT:
            table = load_ciciot()
        case Dataset.EDGE_IIOT:
            table = load_edge_iiot()
        case Dataset.NBAIOT:
            table = load_nbaiot()
    expected = study_config().datasets[dataset]
    if len(table.classes) != expected.flows or expected.benign not in table.names.classes:
        raise DataIntegrityError(
            f"{dataset} has {len(table.classes)} flows and classes {table.names.classes}; "
            + f"expected {expected.flows} flows with {expected.benign}"
        )
    return table


def _store(dataset: Dataset, table: FlowTable, inputs: FileDigest) -> None:
    path = prepared_arrays_path(dataset)
    arrays = {
        ArrayName(FlowPart.MEASURES): table.measures,
        ArrayName(FlowPart.CATEGORIES): table.categories,
        ArrayName(FlowPart.CLASSES): table.classes,
        ArrayName(FlowPart.ORIGINS): table.origins,
    }
    write_arrays(path, arrays)
    manifest = PreparedManifest(
        inputs=inputs,
        arrays=file_digest(path),
        names=table.names,
        vocabulary=fingerprint(table.names),
    )
    write_record(prepared_manifest_path(dataset), manifest)


@stage
def prepare_dataset(dataset: Dataset) -> FlowTable:
    inputs = current_inputs(dataset)
    table = _stored_table(dataset, inputs)
    if table is None:
        table = _load(dataset)
        if current_inputs(dataset) != inputs:
            raise DataIntegrityError(f"Raw inputs changed while preparing {dataset}")
        _store(dataset, table, inputs)
    fields = {LogField.DATASET: dataset, LogField.FLOWS: FlowCount(len(table.classes))}
    emit(LogLevel.INFO, LogEvent.DATASET_PREPARED, fields)
    return table
