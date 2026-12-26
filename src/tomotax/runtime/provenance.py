from functools import cache

from tomotax.config import runtime_settings, study_config
from tomotax.paths import (
    attack_source_files,
    git_file,
    measurement_source_files,
    training_source_files,
)
from tomotax.runtime.logs import emit, step
from tomotax.runtime.storage import fingerprint, sources_fingerprint
from tomotax.types import (
    CommitId,
    FileDigest,
    FileName,
    FrozenRecord,
    GitRecord,
    LogEvent,
    LogField,
    LogFields,
    LogLevel,
    TextEncoding,
    ThreadCount,
    TorchDevice,
)


class Provenance(FrozenRecord):
    commit: CommitId | None
    code: FileDigest
    study_config: FileDigest
    runtime_config: FileDigest
    device: TorchDevice
    tree_threads: ThreadCount


@cache
def program_digest() -> FileDigest:
    return sources_fingerprint(measurement_source_files())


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
def current_provenance() -> Provenance:
    return Provenance(
        commit=_checked_out_commit(),
        code=program_digest(),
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
        LogField.STUDY_CONFIG: found.study_config,
        LogField.RUNTIME_CONFIG: found.runtime_config,
    }
    known: LogFields = {} if found.commit is None else {LogField.COMMIT: found.commit}
    emit(LogLevel.INFO, LogEvent.RUN_STARTED, {**identity, **known})
