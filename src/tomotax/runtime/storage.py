import hashlib
from collections.abc import Generator, Mapping, Set
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from tomotax.paths import partial_path
from tomotax.runtime.logs import step
from tomotax.types import (
    ArrayName,
    DigestAlgorithm,
    FigureBytes,
    FileDigest,
    FileName,
    FrozenRecord,
    RecordText,
    StoredArray,
    TableText,
    TextEncoding,
)


def fingerprint(record: FrozenRecord) -> FileDigest:
    text = record.model_dump_json().encode(TextEncoding.UTF8)
    return FileDigest(hashlib.sha256(text).hexdigest())


@step
def file_digest(path: Path) -> FileDigest:
    with path.open("rb") as handle:
        return FileDigest(hashlib.file_digest(handle, DigestAlgorithm.SHA256).hexdigest())


@step
def sources_fingerprint(files: Mapping[FileName, Path]) -> FileDigest:
    combined = hashlib.sha256()
    for name, path in sorted(files.items()):
        combined.update(f"{name} {file_digest(path)}\n".encode(TextEncoding.UTF8))
    return FileDigest(combined.hexdigest())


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


@step
def remove_files(paths: Set[Path]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


@step
def write_arrays(path: Path, arrays: Mapping[ArrayName, StoredArray]) -> None:
    with _atomic(path) as partial, partial.open("wb") as handle:
        np.savez(handle, allow_pickle=False, **arrays)
