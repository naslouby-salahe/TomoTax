from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from tomotax.config import DeviceDatasetSettings, dataset_settings, runtime_settings
from tomotax.datasets.flows import FlowNames, FlowTable, compress, identify_rows
from tomotax.paths import capture_path
from tomotax.runtime.logs import step
from tomotax.types import (
    CapturePeriod,
    Dataset,
    FlowCount,
    MeasureMatrix,
    OriginName,
    RowIndices,
)

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


def period_origin(device: OriginName, period: CapturePeriod) -> OriginName:
    return OriginName(f"{device} {period}")


def _spread(rows: RowIndices, most: FlowCount) -> RowIndices:
    return rows[np.linspace(0, len(rows) - 1, min(most, len(rows)), dtype=np.int64)]


def choose_period_rows(measures: MeasureMatrix) -> Mapping[CapturePeriod, RowIndices]:
    settings = dataset_settings(Dataset.NBAIOT, DeviceDatasetSettings)
    first_rows = np.sort(np.unique(identify_rows(measures + 0), return_index=True)[1])
    training = math.floor(settings.training_share * len(first_rows))
    held_out = math.floor(settings.test_share * len(first_rows))
    return {
        CapturePeriod.TRAINING: _spread(first_rows[:training], settings.most_training_flows),
        CapturePeriod.TEST: _spread(
            first_rows[len(first_rows) - held_out :], settings.most_test_flows
        ),
    }


@step
def read_capture(path: Path, db: DuckDBPyConnection) -> MeasureMatrix:
    settings = dataset_settings(Dataset.NBAIOT, DeviceDatasetSettings)
    db.execute("set variable source = ?", [path.as_posix()])
    columns = db.sql("""
        select cast(columns(*) as double)
        from read_csv(getvariable('source'), all_varchar = true, header = true)
    """).fetchnumpy()
    return compress(np.column_stack([columns[name] for name in settings.measures]))


@step
def load_nbaiot() -> FlowTable:
    import duckdb

    settings = dataset_settings(Dataset.NBAIOT, DeviceDatasetSettings)
    classes = tuple(settings.captures)
    devices = (*settings.recipients, *settings.partial_devices)
    origins = tuple(period_origin(device, period) for device in devices for period in CapturePeriod)
    measures: list[MeasureMatrix] = []
    labels: list[RowIndices] = []
    sources: list[RowIndices] = []
    with duckdb.connect() as db:
        db.execute("set threads = ?", [runtime_settings().cpu_threads])
        for device in devices:
            for name in settings.classes_on(device):
                capture = read_capture(
                    capture_path(Dataset.NBAIOT, device, settings.captures[name]), db
                )
                for period, rows in choose_period_rows(capture).items():
                    measures.append(capture[rows])
                    labels.append(np.full(len(rows), classes.index(name)))
                    sources.append(np.full(len(rows), origins.index(period_origin(device, period))))
    kept = np.concatenate(measures)
    return FlowTable(
        names=FlowNames(
            measures=settings.measures, categories=(), classes=classes, origins=origins
        ),
        measures=kept,
        categories=np.empty((len(kept), 0), dtype=np.int64),
        classes=np.concatenate(labels),
        origins=np.concatenate(sources),
    )
