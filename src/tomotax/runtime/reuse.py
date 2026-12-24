from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from tomotax.paths import cached_record_path
from tomotax.runtime.logs import emit, step
from tomotax.runtime.storage import fingerprint, write_record
from tomotax.types import (
    CachedStage,
    FailureDetail,
    FileDigest,
    FrozenRecord,
    LogEvent,
    LogField,
    LogLevel,
)


def _stored_record[Record: FrozenRecord](path: Path, model: type[Record]) -> Record | None:
    if not path.is_file():
        return None
    try:
        record = model.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        detail = FailureDetail(f"{path}: {type(error).__name__}: {error}")
        emit(LogLevel.WARNING, LogEvent.RESULT_UNREADABLE, {LogField.DETAIL: detail})
        return None
    emit(LogLevel.DEBUG, LogEvent.RESULT_REUSED, {LogField.KEY: FileDigest(path.stem)})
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
