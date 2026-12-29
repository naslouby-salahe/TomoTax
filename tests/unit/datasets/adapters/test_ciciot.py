import math

import numpy as np
import pytest

from tests.support.raw_data import (
    Row,
    recorded_flow,
    recording_path,
    write_recording,
    write_recordings,
    write_table,
)
from tests.support.run_log import logged
from tests.support.workspace import change_study
from tomotax.config import recording_settings, study_config
from tomotax.datasets.adapters.ciciot import list_recordings, load_ciciot, read_recording
from tomotax.datasets.prepare import prepare_dataset
from tomotax.types import DataIntegrityError, Dataset, LogEvent

RECORDING = "Mirai-udpplain"


def test_every_flow_keeps_its_class_and_recording() -> None:
    write_recordings(2, recordings=2)
    table = load_ciciot()
    assert table.names.classes == recording_settings(Dataset.CICIOT).classes
    assert table.names.measures == study_config().datasets[Dataset.CICIOT].measures
    assert table.names.origins[1] == "Benign_Final/Benign_Final1.pcap.csv"
    assert table.measures.shape == (52, 39)
    assert table.categories.shape == (52, 0)
    assert table.origins.tolist() == [number // 2 for number in range(52)]
    assert table.classes.tolist() == [number // 4 for number in range(52)]
    assert table.measures.item(4, 3) == pytest.approx(math.log1p(1001), rel=1e-6)


def test_the_draw_from_each_recording_is_limited_and_repeatable() -> None:
    write_recordings(30, recordings=1)
    change_study("datasets", "ciciot", "recordings", "flows_per_recording", value=10)
    first, second = load_ciciot(), load_ciciot()
    np.testing.assert_array_equal(first.measures, second.measures)
    assert np.bincount(first.origins).tolist() == [10] * 13
    assert len(np.unique(first.measures, axis=0)) == 130
    change_study("datasets", "ciciot", "recordings", "drawing_seed", value=1)
    assert not np.array_equal(first.measures, load_ciciot().measures)


def test_flows_with_infinite_or_missing_values_are_left_out_and_counted() -> None:
    write_recordings(3, recordings=1)
    broken: list[Row] = [{"Rate": "inf"}, {"Std": ""}, {"Std": "nan"}, {"Rate": "-inf"}]
    kept = [recorded_flow(12, 0, number) for number in range(3)]
    write_recording(RECORDING, 0, [*broken, *kept])
    table = load_ciciot()
    assert np.isfinite(table.measures).all()
    assert np.bincount(table.classes).tolist() == [3] * 13
    assert [record["flows"] for record in logged(LogEvent.UNDEFINED_FLOWS_LEFT_OUT)] == [4]
    assert read_recording(recording_path(RECORDING, 0)).left_out == 4


def test_a_class_without_recordings_is_named() -> None:
    write_recordings(2, recordings=1)
    recording_path(RECORDING, 0).unlink()
    with pytest.raises(DataIntegrityError, match=f"no recording of class {RECORDING}"):
        _ = list_recordings()


def test_a_missing_column_is_named() -> None:
    path = recording_path(RECORDING, 0)
    columns = study_config().datasets[Dataset.CICIOT].measures
    write_table(path, columns[1:], [{"Rate": 1}])
    with pytest.raises(DataIntegrityError, match="Header_Length"):
        _ = read_recording(path)


def test_a_changed_recording_is_prepared_again() -> None:
    write_recordings(2, recordings=2)
    first = prepare_dataset(Dataset.CICIOT)
    write_recording(RECORDING, 1, [recorded_flow(3, 9, number) for number in range(2)])
    second = prepare_dataset(Dataset.CICIOT)
    assert not np.array_equal(first.measures, second.measures)
    assert first.names == second.names
