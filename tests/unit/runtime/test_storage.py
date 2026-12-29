import hashlib
import os
import stat
from pathlib import Path

import numpy as np
import pytest
from dulwich.repo import Repo
from pydantic import field_serializer
from pydantic_core import PydanticSerializationError

from tests.support.run_log import logged
from tests.support.workspace import change_runtime
from tomotax.paths import SourceFile, cached_arrays_path, cached_record_path
from tomotax.runtime import storage
from tomotax.runtime.storage import (
    clear_directory,
    code_digest,
    current_provenance,
    file_digest,
    fingerprint,
    prune_cached_arrays,
    record_run,
    reuse,
    reuse_arrays,
    staged_folders,
    write_record,
    write_text,
)
from tomotax.types import (
    ArrayName,
    CachedStage,
    DataIntegrityError,
    FileDigest,
    FileName,
    FingerprintMode,
    FrozenRecord,
    LogEvent,
    Seed,
    TableText,
)


class _Note(FrozenRecord):
    dataset: FileName


class _Unserializable(FrozenRecord):
    dataset: FileName

    @field_serializer("dataset")
    def refuse(self, _value: FileName) -> FileName:
        raise ValueError("cannot serialize")


def test_file_digest_is_the_sha256_of_the_bytes(tmp_path: Path) -> None:
    target = tmp_path / "payload"
    target.write_bytes(b"abc")
    assert file_digest(target) == hashlib.sha256(b"abc").hexdigest()


def test_record_is_written_into_a_new_directory(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "note.json"
    write_record(target, _Note(dataset=FileName("first")))
    assert _Note.model_validate_json(target.read_bytes()).dataset == "first"
    assert list(target.parent.iterdir()) == [target]


def test_failed_write_keeps_the_first_record_and_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "records" / "note.json"
    write_record(target, _Note(dataset=FileName("first")))

    def refuse(_source: Path, _target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", refuse)
    second = _Note(dataset=FileName("second"))
    with pytest.raises(OSError, match="disk full"):
        write_record(target, second)
    assert _Note.model_validate_json(target.read_bytes()).dataset == "first"
    assert list(target.parent.iterdir()) == [target]


def test_record_that_cannot_be_serialized_leaves_nothing_behind(tmp_path: Path) -> None:
    target = tmp_path / "records" / "note.json"
    record = _Unserializable(dataset=FileName("first"))
    with pytest.raises(PydanticSerializationError):
        write_record(target, record)
    assert not (tmp_path / "records").exists()


def test_written_records_follow_the_usual_file_permissions() -> None:
    mask = os.umask(0o022)
    try:
        target = Path("records") / "record.json"
        write_record(target, _Note(dataset=FileName("sample")))
    finally:
        _ = os.umask(mask)
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    assert list(target.parent.iterdir()) == [target]


def test_a_cleared_folder_never_takes_the_linked_data_with_it(tmp_path: Path) -> None:
    shared = tmp_path / "shared" / "raw.csv"
    write_text(shared, TableText("raw"))
    folder = tmp_path / "outputs"
    write_text(folder / "stale.csv", TableText("stale"))
    (folder / "raw").symlink_to(shared.parent)
    clear_directory(folder)
    assert not folder.exists()
    clear_directory(folder)
    folder.symlink_to(shared.parent)
    with pytest.raises(DataIntegrityError, match="is a link"):
        clear_directory(folder)
    assert shared.read_text("utf-8") == "raw"


def _started() -> dict[str, str]:
    record_run()
    return logged(LogEvent.RUN_STARTED)[-1]


def test_every_run_names_the_commit_it_ran_from() -> None:
    assert "commit" not in _started()
    with Repo.init(".") as repository:
        assert "commit" not in _started()
        author = b"Someone <someone@example.org>"
        commit = repository.get_worktree().commit(message=b"First", author=author, committer=author)
    assert _started()["commit"] == commit.decode()


def test_changing_a_setting_changes_the_digest_of_that_section_only() -> None:
    before = _started()
    assert len({before["code"], before["study_config"], before["runtime_config"]}) == 3
    change_runtime("calls_logged_in_full", value=2)
    after = _started()
    assert after["runtime_config"] != before["runtime_config"]
    assert (after["study_config"], after["code"]) == (before["study_config"], before["code"])


def test_bypassed_fingerprints_ignore_the_code_and_are_marked(tmp_path: Path) -> None:
    source = tmp_path / "module.py"

    def digest(text: str) -> str:
        source.write_text(text, encoding="utf-8")
        storage.source_digest.cache_clear()
        return code_digest((SourceFile(FileName("module.py"), source),))

    assert digest("first") != digest("second")
    assert (_started()["level"], _started()["fingerprints"]) == ("info", "strict")
    change_runtime("fingerprints", value="bypass")
    assert digest("first") == digest("second")
    assert (_started()["level"], _started()["fingerprints"]) == ("warning", "bypass")
    assert current_provenance().fingerprints is FingerprintMode.BYPASS


class Inputs(FrozenRecord):
    seed: Seed


def _compute(seed: int, answer: int) -> Inputs:
    return reuse(
        CachedStage.OUTCOMES, Inputs(seed=Seed(seed)), Inputs, lambda: Inputs(seed=Seed(answer))
    )


def test_a_result_is_computed_once_for_each_input() -> None:
    assert _compute(1, 10).seed == 10
    assert _compute(1, 11).seed == 10
    assert _compute(2, 12).seed == 12


def test_a_damaged_result_is_logged_and_computed_again() -> None:
    _compute(1, 10)
    path = cached_record_path(CachedStage.OUTCOMES, fingerprint(Inputs(seed=Seed(1))))
    path.write_text("damaged", encoding="utf-8")
    assert _compute(1, 11).seed == 11
    assert len(logged(LogEvent.RESULT_UNREADABLE)) == 1


def test_a_failed_computation_leaves_nothing_behind() -> None:
    def fail() -> Inputs:
        raise RuntimeError

    inputs = Inputs(seed=Seed(1))
    with pytest.raises(RuntimeError):
        reuse(CachedStage.OUTCOMES, inputs, Inputs, fail)
    assert _compute(1, 3).seed == 3


def test_arrays_are_stored_once_and_rebuilt_when_damaged() -> None:
    inputs, name = Inputs(seed=Seed(5)), ArrayName("numbers")

    def ask(value: int) -> bytes:
        found = reuse_arrays(CachedStage.EVIDENCE, inputs, lambda: {name: np.array([value])})
        return found[name].tobytes()

    first = ask(1)
    assert ask(2) == first
    cached_arrays_path(CachedStage.EVIDENCE, fingerprint(inputs)).write_bytes(b"damaged")
    second = ask(3)
    assert second != first
    assert ask(4) == second
    assert len(logged(LogEvent.RESULT_UNREADABLE)) == 1


def test_the_oldest_arrays_are_removed_once_the_cache_is_full() -> None:
    change_runtime("largest_cache_gib", value=3000 / 2**30)
    paths = [
        cached_arrays_path(CachedStage.EVIDENCE, FileDigest(f"{index:064d}")) for index in range(4)
    ]
    for age, path in enumerate(paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(1000))
        os.utime(path, (100 - age, 100 - age))
    prune_cached_arrays()
    assert [path.is_file() for path in paths] == [True, True, True, False]


def test_staging_failure_preserves_existing_folders(tmp_path: Path) -> None:
    root = tmp_path / "published"
    root.mkdir()
    folders = (root / "first", root / "second")
    for folder in folders:
        folder.mkdir()
        (folder / "record").write_text("old", encoding="utf-8")

    def fail_during_staging() -> None:
        with staged_folders(folders) as staged:
            (staged[0] / "record").write_text("new", encoding="utf-8")
            raise RuntimeError("render failed")

    with pytest.raises(RuntimeError, match="render failed"):
        fail_during_staging()
    assert [(folder / "record").read_text("utf-8") for folder in folders] == ["old", "old"]
    assert set(root.iterdir()) == set(folders)


def test_failed_install_rolls_back_all_result_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "published"
    root.mkdir()
    folders = (root / "first", root / "second")
    for folder in folders:
        folder.mkdir()
        (folder / "record").write_text("old", encoding="utf-8")
    replace = Path.replace

    def fail_second(source: Path, target: Path) -> Path:
        if target == folders[1] and source.parent != root:
            raise OSError("install failed")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_second)

    def install_results() -> None:
        with staged_folders(folders) as staged:
            for folder in staged:
                (folder / "record").write_text("new", encoding="utf-8")

    with pytest.raises(OSError, match="install failed"):
        install_results()
    assert [(folder / "record").read_text("utf-8") for folder in folders] == ["old", "old"]
    assert set(root.iterdir()) == set(folders)


def test_staging_refuses_a_link_or_existing_backup(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    target = tmp_path / "result"
    target.symlink_to(shared, target_is_directory=True)
    with (
        pytest.raises(DataIntegrityError, match="Cannot safely replace"),
        staged_folders((target,)),
    ):
        pass
    target.unlink()
    backup = tmp_path / "result.999999.partial"
    backup.mkdir()
    with (
        pytest.raises(DataIntegrityError, match="Cannot safely replace"),
        staged_folders((target,)),
    ):
        pass
    assert shared.is_dir()
    assert backup.is_dir()
