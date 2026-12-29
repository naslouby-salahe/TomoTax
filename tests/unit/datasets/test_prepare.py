import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from tests.support.raw_data import write_devices, write_hosts
from tests.support.run_log import logged
from tests.support.workspace import change_study
from tomotax.datasets import prepare
from tomotax.datasets.adapters.ton_iot import load_ton_iot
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


def test_content_change_with_restored_timestamp_invalidates_inputs() -> None:
    write_hosts(3)
    dataset = Dataset.TON_IOT
    (source,) = raw_files(dataset)
    original = prepare.current_inputs(dataset)
    first = prepare_dataset(dataset)
    status = source.stat()
    content = source.read_bytes()
    replaced = content.replace(b",0.001,", b",0.009,", 1)
    assert content != replaced
    source.write_bytes(replaced)
    os.utime(source, ns=(status.st_atime_ns, status.st_mtime_ns))
    assert prepare.current_inputs(dataset) != original
    assert not np.array_equal(first.measures, prepare_dataset(dataset).measures)


def test_timestamp_change_alone_keeps_content_identity() -> None:
    write_hosts(3)
    dataset = Dataset.TON_IOT
    (source,) = raw_files(dataset)
    original = prepare.current_inputs(dataset)
    os.utime(source, (1, 1))
    assert prepare.current_inputs(dataset) == original


def test_permuted_class_names_are_rebuilt() -> None:
    write_hosts(3)
    first = prepare_dataset(Dataset.TON_IOT)
    path = prepared_manifest_path(Dataset.TON_IOT)
    record = prepare.PreparedManifest.model_validate_json(path.read_bytes())
    swapped = record.names.model_copy(update={"classes": record.names.classes[::-1]})
    path.write_text(record.model_copy(update={"names": swapped}).model_dump_json())
    assert_same(first, prepare_dataset(Dataset.TON_IOT))
    assert len(logged(LogEvent.PREPARED_DATA_UNREADABLE)) == 1


def test_changed_source_during_load_cannot_publish(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(3)

    def change_source() -> FlowTable:
        table = load_ton_iot()
        (source,) = raw_files(Dataset.TON_IOT)
        with source.open("ab") as handle:
            handle.write(b"\n")
        return table

    monkeypatch.setattr(prepare, "load_ton_iot", change_source)
    with pytest.raises(DataIntegrityError, match="changed while preparing"):
        prepare_dataset(Dataset.TON_IOT)
    assert not prepared_manifest_path(Dataset.TON_IOT).exists()


def test_unchanged_source_is_hashed_once_per_process(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(3)
    first = prepare.current_inputs(Dataset.TON_IOT)

    def refuse_hash(path: Path) -> None:
        raise AssertionError(f"Unchanged source read again: {path}")

    monkeypatch.setattr(prepare, "file_digest", refuse_hash)
    assert prepare.current_inputs(Dataset.TON_IOT) == first
