from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from tests.support.raw_data import write_devices, write_hosts
from tests.support.run_log import logged
from tests.support.workspace import change_study
from tomotax.datasets import prepare
from tomotax.datasets.flows import FlowTable
from tomotax.datasets.prepare import prepare_dataset
from tomotax.paths import prepared_arrays_path, prepared_manifest_path, raw_files
from tomotax.types import DataIntegrityError, Dataset, LogEvent


def refuse(dataset: Dataset) -> FlowTable:
    raise AssertionError(f"{dataset} was rebuilt")


def assert_same(first: FlowTable, second: FlowTable) -> None:
    assert first.names == second.names
    np.testing.assert_array_equal(first.measures, second.measures, strict=True)
    np.testing.assert_array_equal(first.categories, second.categories, strict=True)
    np.testing.assert_array_equal(first.classes, second.classes, strict=True)
    np.testing.assert_array_equal(first.origins, second.origins, strict=True)


def test_a_second_call_reads_the_stored_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(3)
    first = prepare_dataset(Dataset.TON_IOT)
    monkeypatch.setattr(prepare, "_load", refuse)
    assert_same(first, prepare_dataset(Dataset.TON_IOT))


def test_changed_raw_files_are_prepared_again() -> None:
    write_hosts(3)
    prepare_dataset(Dataset.TON_IOT)
    write_hosts(4)
    assert len(prepare_dataset(Dataset.TON_IOT).classes) == 40


@pytest.mark.parametrize("target", [prepared_arrays_path, prepared_manifest_path])
def test_a_damaged_copy_is_logged_and_rebuilt(target: Callable[[Dataset], Path]) -> None:
    write_hosts(3)
    first = prepare_dataset(Dataset.TON_IOT)
    target(Dataset.TON_IOT).write_bytes(b"damaged")
    assert_same(first, prepare_dataset(Dataset.TON_IOT))
    assert len(logged(LogEvent.PREPARED_DATA_UNREADABLE)) == 1


def test_missing_raw_data_are_named() -> None:
    with pytest.raises(DataIntegrityError, match="TON-IoT"):
        prepare_dataset(Dataset.TON_IOT)


def test_an_unexpected_number_of_flows_is_rejected() -> None:
    write_hosts(3)
    change_study("datasets", "ton_iot", "flows", value=31)
    with pytest.raises(DataIntegrityError, match="expected 31 flows"):
        prepare_dataset(Dataset.TON_IOT)


def test_a_missing_device_capture_is_named() -> None:
    write_devices(3)
    raw_files(Dataset.NBAIOT)[4].unlink()
    with pytest.raises(DataIntegrityError, match=r"Danmini_Doorbell/gafgyt_attacks/tcp\.csv"):
        prepare_dataset(Dataset.NBAIOT)
