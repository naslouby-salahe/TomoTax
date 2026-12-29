import numpy as np
import pytest

from tests.support.raw_data import write_capture, write_devices
from tests.support.workspace import change_study
from tomotax.config import DeviceDatasetSettings, dataset_settings
from tomotax.datasets.adapters.nbaiot import (
    choose_period_rows,
    load_nbaiot,
    period_origin,
    read_capture,
)
from tomotax.datasets.flows import compress
from tomotax.paths import capture_path
from tomotax.types import CapturePeriod, ClassName, Dataset, FileName, OriginName

DEVICE = OriginName("Danmini_Doorbell")


def test_periods_follow_the_first_appearance_of_each_flow() -> None:
    values = np.repeat(np.arange(100, 0, -1), 2)
    rows = choose_period_rows(np.stack([values, values], axis=1).astype(np.float32))
    training, test = (values[rows[period]] for period in CapturePeriod)
    assert training.tolist() == list(range(100, 40, -1))
    assert test.tolist() == list(range(25, 0, -1))


def test_large_periods_are_sampled_evenly() -> None:
    change_study("datasets", "nbaiot", "most_training_flows", value=3)
    change_study("datasets", "nbaiot", "most_test_flows", value=2)
    rows = choose_period_rows(np.arange(100, dtype=np.float32)[:, None])
    assert rows[CapturePeriod.TRAINING].tolist() == [0, 29, 59]
    assert rows[CapturePeriod.TEST].tolist() == [75, 99]


def test_a_capture_keeps_the_order_of_its_file() -> None:
    import duckdb

    write_devices(3)
    write_capture(DEVICE, ClassName("benign"), [5, 1, 3])
    with duckdb.connect() as db:
        measures = read_capture(capture_path(Dataset.NBAIOT, DEVICE, _benign_file()), db)
    np.testing.assert_array_equal(measures[:, 0], compress(np.array([5, 1, 3])))
    assert measures.shape == (3, 3)


def _benign_file() -> FileName:
    settings = dataset_settings(Dataset.NBAIOT, DeviceDatasetSettings)
    return settings.captures[settings.benign]


def test_every_device_has_a_training_and_a_test_period() -> None:
    write_devices(20)
    table = load_nbaiot()
    assert len(table.names.origins) == 18
    assert table.measures.shape == (89 * 17, 3)
    for period, flows in ((CapturePeriod.TRAINING, 12), (CapturePeriod.TEST, 5)):
        origin = table.names.origins.index(period_origin(DEVICE, period))
        assert np.bincount(table.classes[table.origins == origin]).tolist() == [flows] * 11
    partial = table.names.origins.index(
        period_origin(OriginName("Ennio_Doorbell"), CapturePeriod.TRAINING)
    )
    assert np.bincount(table.classes[table.origins == partial]).tolist() == [12] * 6


def test_a_capture_with_unreadable_numbers_stops_the_load() -> None:
    import duckdb

    write_devices(3)
    path = capture_path(Dataset.NBAIOT, DEVICE, _benign_file())
    path.write_text(path.read_text("utf-8").replace("-0.5", "broken", 1), "utf-8")
    with (
        duckdb.connect() as db,
        pytest.raises(duckdb.ConversionException, match="Could not convert string 'broken'"),
    ):
        read_capture(path, db)
