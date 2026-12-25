import csv
from collections.abc import Iterable, Sequence
from io import StringIO
from itertools import groupby

import numpy as np

from tomotax.evaluation.outcomes import RunOutcome, measured
from tomotax.paths import runs_table_path, summary_table_path
from tomotax.runtime.logs import stage
from tomotax.runtime.storage import write_text
from tomotax.types import (
    ConditionName,
    Dataset,
    FrozenRecord,
    LabelCount,
    Measure,
    MeasureVector,
    Method,
    Study,
    TableColumn,
    TableMark,
    TableText,
)


class Cell(FrozenRecord):
    dataset: Dataset
    labels: LabelCount
    condition: ConditionName
    method: Method


def _cell(outcome: RunOutcome) -> Cell:
    return Cell(
        dataset=outcome.dataset,
        labels=outcome.labels,
        condition=outcome.condition,
        method=outcome.method,
    )


def _cell_texts(cell: Cell) -> list[TableText]:
    texts = (cell.dataset, f"{cell.labels}", cell.condition, cell.method)
    return [TableText(text) for text in texts]


def _joined(header: Sequence[TableText], rows: Iterable[Sequence[TableText]]) -> TableText:
    target = StringIO()
    writer = csv.writer(target, lineterminator=TableMark.NEW_LINE)
    writer.writerow(header)
    writer.writerows(rows)
    return TableText(target.getvalue())


def _header(last: TableColumn) -> list[TableText]:
    names = (
        TableColumn.DATASET,
        TableColumn.LABELS,
        TableColumn.CONDITION,
        TableColumn.METHOD,
        last,
    )
    return [TableText(name) for name in names]


def _values(outcomes: Sequence[RunOutcome], measure: Measure) -> MeasureVector:
    return np.array([measured(outcome)[measure] for outcome in outcomes], dtype=np.float64)


def runs_table(outcomes: Sequence[RunOutcome]) -> TableText:
    return _joined(
        [*_header(TableColumn.SEED), *map(TableText, Measure)],
        [
            [
                *_cell_texts(_cell(outcome)),
                TableText(f"{outcome.seed}"),
                *[TableText(f"{measured(outcome)[measure]:.6f}") for measure in Measure],
            ]
            for outcome in outcomes
        ],
    )


def summary_table(outcomes: Sequence[RunOutcome]) -> TableText:
    ordered = sorted(outcomes, key=lambda item: _cell_texts(_cell(item)))
    rows: list[list[TableText]] = []
    for cell, group in groupby(ordered, key=_cell):
        members = tuple(group)
        spread = [_values(members, measure) for measure in Measure]
        means = [TableText(f"{values.mean():.4f} ± {values.std():.4f}") for values in spread]
        rows.append([*_cell_texts(cell), TableText(f"{len(members)}"), *means])
    return _joined([*_header(TableColumn.SEEDS), *map(TableText, Measure)], rows)


@stage
def write_study_tables(study: Study, outcomes: Sequence[RunOutcome]) -> None:
    write_text(runs_table_path(study), runs_table(outcomes))
    write_text(summary_table_path(study), summary_table(outcomes))
