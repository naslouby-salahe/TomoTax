from datetime import UTC, datetime
from pathlib import Path

from tomotax.config import study_config
from tomotax.paths import (
    every_source_file,
    partial_path,
    raw_source,
    run_log_path,
)
from tomotax.types import (
    Dataset,
    FileName,
)


def test_raw_sources_sit_under_the_raw_data_folder() -> None:
    for dataset in Dataset:
        expected = Path("data/raw") / study_config().datasets[dataset].source
        assert raw_source(dataset) == expected


def test_a_partial_file_sits_beside_its_target() -> None:
    target = Path("outputs/reports/doctor.json")
    partial = partial_path(target)
    assert partial.parent == target.parent
    assert partial.name.startswith(target.name)
    assert partial != target


def test_run_logs_are_named_by_their_start_and_sort_by_time() -> None:
    first = run_log_path(datetime(2026, 1, 2, 3, 4, 5, 6, tzinfo=UTC))
    second = run_log_path(datetime(2026, 1, 2, 3, 4, 5, 7, tzinfo=UTC))
    assert first == Path("outputs/logs/20260102T030405000006Z.jsonl")
    assert first < second


def test_every_source_file_is_listed_by_its_place_in_the_package() -> None:
    files = every_source_file()
    assert FileName("cli.py") in files
    assert FileName("runtime/logs.py") in files
    assert all(path.is_file() for path in files.values())
