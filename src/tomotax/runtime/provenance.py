from functools import cache

from tomotax.config import runtime_settings, study_config
from tomotax.paths import (
    attack_source_files,
    every_source_file,
    git_file,
    training_source_files,
)
from tomotax.runtime.logs import emit, step
from tomotax.runtime.storage import fingerprint, sources_fingerprint
from tomotax.types import (
    CommitId,
    FileDigest,
    FileName,
    GitRecord,
    LogEvent,
    LogField,
    LogFields,
    LogLevel,
    TextEncoding,
)


@cache
def program_digest() -> FileDigest:
    return sources_fingerprint(every_source_file())


@cache
def training_digest() -> FileDigest:
    return sources_fingerprint(training_source_files())


@cache
def attack_digest() -> FileDigest:
    return sources_fingerprint(attack_source_files())


def _checked_out_commit() -> CommitId | None:
    head = git_file(FileName(GitRecord.HEAD))
    if not head.is_file():
        return None
    text = head.read_text(encoding=TextEncoding.UTF8).strip()
    if not text.startswith(GitRecord.SYMBOLIC):
        return CommitId(text)
    reference = FileName(text.removeprefix(GitRecord.SYMBOLIC))
    loose = git_file(reference)
    if loose.is_file():
        return CommitId(loose.read_text(encoding=TextEncoding.UTF8).strip())
    packed = git_file(FileName(GitRecord.PACKED_REFS))
    if not packed.is_file():
        return None
    for line in packed.read_text(encoding=TextEncoding.UTF8).splitlines():
        commit, _, name = line.partition(" ")
        if name == reference:
            return CommitId(commit)
    return None


@step
def record_run() -> None:
    commit = _checked_out_commit()
    identity: LogFields = {
        LogField.CODE: program_digest(),
        LogField.STUDY_CONFIG: fingerprint(study_config()),
        LogField.RUNTIME_CONFIG: fingerprint(runtime_settings()),
    }
    known: LogFields = {} if commit is None else {LogField.COMMIT: commit}
    emit(LogLevel.INFO, LogEvent.RUN_STARTED, {**identity, **known})
