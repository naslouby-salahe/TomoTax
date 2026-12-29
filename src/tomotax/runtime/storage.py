import hashlib
import shutil
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
from dulwich.errors import NotGitRepository
from dulwich.repo import Repo
from filelock import FileLock, Timeout
from numpy.lib.npyio import NpzFile
from pydantic import ValidationError

from tomotax.config import runtime_settings, study_config
from tomotax.paths import (
    SourceFile,
    cached_arrays,
    cached_arrays_path,
    cached_record_path,
    measurement_source_files,
    partial_folders,
    partial_path,
    publication_lock_path,
    staged_folder,
)
from tomotax.runtime.logs import emit, step
from tomotax.types import (
    ArrayName,
    ByteCount,
    CachedStage,
    CommitId,
    DataIntegrityError,
    DigestAlgorithm,
    FailureDetail,
    FigureBytes,
    FileDigest,
    FingerprintMode,
    FrozenRecord,
    LogEvent,
    LogField,
    LogFields,
    LogLevel,
    RecordText,
    StoredArray,
    TableText,
    TextEncoding,
    ThreadCount,
    TorchDevice,
    Unit,
)


def fingerprint(record: FrozenRecord) -> FileDigest:
    text = record.model_dump_json().encode(TextEncoding.UTF8)
    return FileDigest(hashlib.sha256(text).hexdigest())


@step
def file_digest(path: Path) -> FileDigest:
    with path.open("rb") as handle:
        return FileDigest(hashlib.file_digest(handle, DigestAlgorithm.SHA256).hexdigest())


@cache
def source_digest(files: tuple[SourceFile, ...]) -> FileDigest:
    combined = hashlib.sha256()
    for file in files:
        combined.update(f"{file.name} {file_digest(file.path)}\n".encode(TextEncoding.UTF8))
    return FileDigest(combined.hexdigest())


def code_digest(files: tuple[SourceFile, ...]) -> FileDigest:
    is_bypassed = runtime_settings().fingerprints is FingerprintMode.BYPASS
    return source_digest(() if is_bypassed else files)


@contextmanager
def _atomic(path: Path) -> Generator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_path(path)
    try:
        yield partial
        _ = partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


@step
def write_text(path: Path, text: TableText | RecordText) -> None:
    with _atomic(path) as partial:
        _ = partial.write_text(text, encoding=TextEncoding.UTF8)


@step
def write_figure(path: Path, data: FigureBytes) -> None:
    with _atomic(path) as partial:
        _ = partial.write_bytes(data)


@step
def write_record(path: Path, record: FrozenRecord) -> None:
    write_text(path, RecordText(record.model_dump_json()))


def clear_directory(path: Path) -> None:
    if path.is_symlink():
        raise DataIntegrityError(f"{path} is a link. Only a real folder can be cleared")
    if path.exists():
        shutil.rmtree(path)


def _restore_folders(targets: tuple[Path, ...], stages: tuple[Path, ...]) -> None:
    for target, stage in reversed(tuple(zip(targets, stages, strict=True))):
        backup = partial_path(target)
        if not stage.exists() and target.exists():
            clear_directory(target)
        if backup.exists():
            _ = backup.replace(target)


@step
def _install_folders(targets: tuple[Path, ...], stages: tuple[Path, ...]) -> None:
    installed = False
    try:
        for target, stage in zip(targets, stages, strict=True):
            if target.exists():
                _ = target.replace(partial_path(target))
            _ = stage.replace(target)
        installed = True
    finally:
        if not installed:
            _restore_folders(targets, stages)
    for target in targets:
        clear_directory(partial_path(target))


@step
def _staging_parent(targets: tuple[Path, ...]) -> Path:
    if not targets or len(set(targets)) != len(targets):
        raise DataIntegrityError("Expected distinct result folders")
    parent = targets[0].parent
    if parent.is_symlink():
        raise DataIntegrityError(f"Results parent is a link: {parent}")
    if any(target.parent != parent for target in targets):
        raise DataIntegrityError("Result folders must share a parent")
    parent.mkdir(parents=True, exist_ok=True)
    for target in targets:
        backups = partial_folders(target)
        if target.is_symlink() or backups:
            raise DataIntegrityError(f"Cannot safely replace {target}; inspect {backups}")
    return parent


@step
def _stage_copies(targets: tuple[Path, ...], folder: Path) -> tuple[Path, ...]:
    stages = tuple(staged_folder(folder, target) for target in targets)
    for target, stage in zip(targets, stages, strict=True):
        if target.exists():
            _ = shutil.copytree(target, stage, symlinks=True)
        else:
            stage.mkdir()
    return stages


@contextmanager
def staged_folders(targets: tuple[Path, ...]) -> Generator[tuple[Path, ...]]:
    parent = _staging_parent(targets)
    with TemporaryDirectory(dir=parent) as temporary:
        stages = _stage_copies(targets, Path(temporary))
        yield stages
        _install_folders(targets, stages)


@step
def _publication_lock_file() -> Path:
    path = publication_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise DataIntegrityError(f"Publication lock is a link: {path}")
    return path


@contextmanager
def publication_lock() -> Generator[None]:
    path = _publication_lock_file()
    try:
        with FileLock(path, timeout=0, preserve_lock_file=True):
            yield
    except Timeout as error:
        raise DataIntegrityError("Another publication is already in progress") from error


@step
def write_arrays(path: Path, arrays: Mapping[ArrayName, StoredArray]) -> None:
    with _atomic(path) as partial, partial.open("wb") as handle:
        np.savez(handle, allow_pickle=False, **arrays)


class Provenance(FrozenRecord):
    commit: CommitId | None
    code: FileDigest
    fingerprints: FingerprintMode
    study_config: FileDigest
    runtime_config: FileDigest
    device: TorchDevice
    tree_threads: ThreadCount


def _checked_out_commit() -> CommitId | None:
    try:
        with Repo.discover() as repository:
            return CommitId(repository.head().decode())
    except (NotGitRepository, KeyError) as error:
        detail = FailureDetail(f"{type(error).__name__}: {error}")
        emit(LogLevel.DEBUG, LogEvent.COMMIT_UNKNOWN, {LogField.DETAIL: detail})
        return None


@step
def current_provenance() -> Provenance:
    return Provenance(
        commit=_checked_out_commit(),
        code=code_digest(measurement_source_files()),
        fingerprints=runtime_settings().fingerprints,
        study_config=fingerprint(study_config()),
        runtime_config=fingerprint(runtime_settings()),
        device=runtime_settings().device,
        tree_threads=runtime_settings().cpu_threads,
    )


@step
def record_run() -> None:
    found = current_provenance()
    identity: LogFields = {
        LogField.CODE: found.code,
        LogField.FINGERPRINTS: found.fingerprints,
        LogField.STUDY_CONFIG: found.study_config,
        LogField.RUNTIME_CONFIG: found.runtime_config,
    }
    known: LogFields = {} if found.commit is None else {LogField.COMMIT: found.commit}
    is_strict = found.fingerprints is FingerprintMode.STRICT
    level = LogLevel.INFO if is_strict else LogLevel.WARNING
    emit(level, LogEvent.RUN_STARTED, {**identity, **known})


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


def _report_miss(path: Path) -> None:
    emit(LogLevel.DEBUG, LogEvent.RESULT_MISSING, {LogField.KEY: FileDigest(path.stem)})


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
        _report_miss(path)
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
    _report_miss(path)
    arrays = compute()
    write_arrays(path, arrays)
    return arrays
