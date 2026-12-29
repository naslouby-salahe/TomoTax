from datetime import UTC, datetime
from pathlib import Path

from tests.support.raw_data import recording_path, write_recordings
from tomotax.config import study_config
from tomotax.paths import (
    attack_source_files,
    every_source_file,
    figure_file,
    loader_source_files,
    measurement_source_files,
    partial_path,
    published_file,
    published_folder,
    raw_files,
    raw_source,
    recorded_files,
    run_log_path,
    training_source_files,
)
from tomotax.types import ClassName, ConditionName, Dataset, FigureName, Study


def test_raw_sources_sit_under_the_raw_data_folder() -> None:
    for dataset in Dataset:
        expected = Path("data/raw") / study_config().datasets[dataset].source
        assert raw_source(dataset) == expected


def test_a_dataset_of_devices_has_one_file_for_each_capture() -> None:
    files = raw_files(Dataset.NBAIOT)
    assert len(files) == len(set(files)) == 7 * 11 + 2 * 6
    assert Path("data/raw/N-BaIoT/Ennio_Doorbell/benign_traffic.csv") in files
    assert raw_files(Dataset.TON_IOT) == (raw_source(Dataset.TON_IOT),)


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
    files = {file.name: file.path for file in every_source_file()}
    assert {"cli.py", "runtime/logs.py"} <= set(files)
    assert all(path.is_file() for path in files.values())


def test_reporting_code_is_not_part_of_a_measurement() -> None:
    left_out = set(every_source_file()) - set(measurement_source_files())
    names = {file.name for file in left_out}
    assert {"cli.py", "reporting/tables.py"} <= names
    assert all(name == "cli.py" or name.startswith("reporting/") for name in names)


def test_attacks_are_kept_apart_from_the_code_that_trains_without_them() -> None:
    training = {file.name for file in training_source_files()}
    attacks = {file.name for file in attack_source_files()}
    assert attacks == {"federation/attacks.py"}
    assert not attacks & training
    assert {"datasets/adapters/ton_iot.py", "learning/trees.py", "federation/rounds.py"} <= training
    assert not {"cli.py", "core/fusion.py", "experiment/runs.py"} & training


def test_a_dataset_depends_on_its_own_adapter_and_the_shared_loader() -> None:
    for dataset in Dataset:
        names = {file.name for file in loader_source_files(dataset)}
        assert names == {f"datasets/adapters/{dataset}.py", "datasets/flows.py"}


def test_a_dataset_is_one_file_or_the_recordings_of_its_classes() -> None:
    assert raw_files(Dataset.TON_IOT) == (raw_source(Dataset.TON_IOT),)
    assert raw_files(Dataset.CICIOT) == ()
    write_recordings(1, recordings=2)
    unused = recording_path("Unused", 0)
    unused.parent.mkdir()
    unused.touch()
    assert len(raw_files(Dataset.CICIOT)) == 26
    assert recorded_files(Dataset.CICIOT, ClassName("Mirai-udpplain")) == (
        recording_path("Mirai-udpplain", 0),
        recording_path("Mirai-udpplain", 1),
    )


def test_a_figure_is_named_by_its_subject() -> None:
    name = figure_file(FigureName.GAINS, ConditionName("8 peers"))
    path = published_file(published_folder(Study.ROBUSTNESS), name)
    assert path == Path("results/robustness/gains_by_cell_8_peers")
