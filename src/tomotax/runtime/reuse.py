from collections.abc import Callable, Mapping
from pathlib import Path
from zipfile import BadZipFile

from numpy.lib.npyio import NpzFile
from pydantic import ValidationError

from tomotax.config import runtime_settings
from tomotax.paths import cached_arrays, cached_arrays_path, cached_record_path
from tomotax.runtime.logs import emit, step
from tomotax.runtime.storage import fingerprint, write_arrays, write_record
from tomotax.types import (
    ArrayName,
    ByteCount,
    CachedStage,
    FailureDetail,
    FileDigest,
    FrozenRecord,
    LogEvent,
    LogField,
    LogFields,
    LogLevel,
    StoredArray,
    Unit,
)


@step
def prune_cached_arrays() -> None:
    allowance = runtime_settings().largest_cache_gib * Unit.BYTES_PER_GIBIBYTE
    found = [(path.stat(), path) for path in cached_arrays()]
    kept = ByteCount(0)
    for status, path in sorted(found, key=lambda item: item[0].st_mtime_ns, reverse=True):
        kept = ByteCount(kept + status.st_size)
        if kept > allowance:
            path.unlink(missing_ok=True)


def _damage(path: Path, error: Exception) -> LogFields:
    return {LogField.DETAIL: FailureDetail(f"{path}: {type(error).__name__}: {error}")}


def _report_reuse(path: Path) -> None:
    emit(LogLevel.DEBUG, LogEvent.RESULT_REUSED, {LogField.KEY: FileDigest(path.stem)})


def _stored_record[Record: FrozenRecord](path: Path, model: type[Record]) -> Record | None:
    if not path.is_file():
        return None
    try:
        record = model.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        emit(LogLevel.WARNING, LogEvent.RESULT_UNREADABLE, _damage(path, error))
        return None
    _report_reuse(path)
    return record


@step
def reuse[Record: FrozenRecord](
    kind: CachedStage, inputs: FrozenRecord, model: type[Record], compute: Callable[[], Record]
) -> Record:
    path = cached_record_path(kind, fingerprint(inputs))
    record = _stored_record(path, model)
    if record is None:
        record = compute()
        write_record(path, record)
    return record


def _stored_arrays(path: Path) -> dict[ArrayName, StoredArray] | None:
    try:
        with path.open("rb") as handle, NpzFile(handle, allow_pickle=False) as archive:
            return {ArrayName(name): archive[name] for name in archive.files}
    except (OSError, ValueError, EOFError, BadZipFile) as error:
        emit(LogLevel.WARNING, LogEvent.RESULT_UNREADABLE, _damage(path, error))
        return None


@step
def reuse_arrays(
    kind: CachedStage,
    inputs: FrozenRecord,
    compute: Callable[[], Mapping[ArrayName, StoredArray]],
) -> Mapping[ArrayName, StoredArray]:
    path = cached_arrays_path(kind, fingerprint(inputs))
    found = _stored_arrays(path) if path.is_file() else None
    if found is not None:
        _report_reuse(path)
        return found
    arrays = compute()
    write_arrays(path, arrays)
    return arrays
