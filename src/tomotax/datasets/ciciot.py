from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tomotax.config import recording_settings, runtime_settings, study_config
from tomotax.datasets.flows import FlowNames, FlowTable, compress
from tomotax.paths import raw_source, recorded_files
from tomotax.runtime.logs import emit, step
from tomotax.runtime.randomness import random_generator
from tomotax.types import (
    ClassIndex,
    ClassName,
    DataIntegrityError,
    Dataset,
    FlowCount,
    LogEvent,
    LogField,
    LogLevel,
    OriginName,
    RandomStream,
    StoredArray,
)


@dataclass(frozen=True, slots=True)
class Recording:
    name: OriginName
    class_index: ClassIndex
    path: Path


@dataclass(frozen=True, slots=True)
class DefinedFlows:
    measures: StoredArray
    left_out: FlowCount


def list_recordings() -> tuple[Recording, ...]:
    source = raw_source(Dataset.CICIOT)
    found: list[Recording] = []
    for index, name in enumerate(recording_settings(Dataset.CICIOT).classes):
        paths = recorded_files(Dataset.CICIOT, name)
        if not paths:
            raise DataIntegrityError(f"{Dataset.CICIOT} has no recording of class {name}")
        found.extend(
            Recording(OriginName(path.relative_to(source).as_posix()), ClassIndex(index), path)
            for path in paths
        )
    return tuple(found)


@step
def read_recording(path: Path) -> DefinedFlows:
    import duckdb

    wanted = study_config().datasets[Dataset.CICIOT].measures
    with duckdb.connect() as db:
        db.execute("set threads = ?", [runtime_settings().cpu_threads])
        db.execute("set variable source = ?", [path.as_posix()])
        db.execute("set variable measures = ?", [wanted])
        table = db.sql(
            "select cast(columns(name -> list_contains(getvariable('measures'), name)) as double) "
            + "from read_csv(getvariable('source'), all_varchar = true, header = true, delim = ',')"
        ).fetchnumpy()
    missing = sorted(set(wanted) - set(table))
    if missing:
        raise DataIntegrityError(f"{path} lacks the columns {missing}")
    columns = [np.ma.filled(table[name].astype(np.float64), np.nan) for name in wanted]
    measures = np.column_stack(columns)
    defined = np.isfinite(measures).all(axis=1)
    return DefinedFlows(measures[defined], FlowCount(len(np.flatnonzero(~defined))))


@step
def load_ciciot() -> FlowTable:
    settings = recording_settings(Dataset.CICIOT)
    generator = random_generator(settings.drawing_seed, RandomStream.RECORDED_FLOWS)
    recordings = list_recordings()
    drawn: list[StoredArray] = []
    left_out = FlowCount(0)
    for recording in recordings:
        flows = read_recording(recording.path)
        chosen = generator.permutation(len(flows.measures))[: settings.flows_per_recording]
        drawn.append(flows.measures[np.sort(chosen)])
        left_out = FlowCount(left_out + flows.left_out)
    fields = {LogField.DATASET: Dataset.CICIOT, LogField.FLOWS: left_out}
    emit(LogLevel.INFO, LogEvent.UNDEFINED_FLOWS_LEFT_OUT, fields)
    origins = np.repeat(np.arange(len(recordings)), list(map(len, drawn)))
    measures = compress(np.concatenate(drawn))
    return FlowTable(
        names=FlowNames(
            measures=study_config().datasets[Dataset.CICIOT].measures,
            categories=(),
            classes=tuple(map(ClassName, settings.classes)),
            origins=tuple(recording.name for recording in recordings),
        ),
        measures=measures,
        categories=np.empty((len(measures), 0), dtype=np.int64),
        classes=np.array([recording.class_index for recording in recordings])[origins],
        origins=origins,
    )
