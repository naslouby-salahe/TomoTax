import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from io import StringIO
from itertools import groupby

import numpy as np

from tomotax.config import runtime_settings, study_config
from tomotax.evaluation.outcomes import RunOutcome, measured
from tomotax.evaluation.statistics import (
    Cell,
    CellDifference,
    CellSummary,
    ClassComparison,
    Comparison,
    DefenseReport,
    Interval,
    Treatment,
    TreatmentOverview,
    seed_deviation,
)
from tomotax.experiment.deployment import Deployment
from tomotax.paths import runs_table_path, summary_table_path
from tomotax.reporting.records import StudyScope, record_study
from tomotax.runtime.logs import stage
from tomotax.runtime.storage import write_text
from tomotax.types import (
    ConditionName,
    CostFinding,
    Dataset,
    DisplayText,
    Finding,
    Kibibytes,
    Measure,
    Measurement,
    Method,
    Probability,
    Share,
    Spread,
    TableColumn,
    TableMark,
    TableText,
)


@dataclass(frozen=True, slots=True)
class Table:
    header: tuple[TableText, ...]
    rows: tuple[tuple[TableText, ...], ...]


def readable(
    name: ConditionName | Method | Dataset | Finding | Measure | CostFinding,
) -> DisplayText:
    return DisplayText(name.replace(TableMark.WORD_BREAK, TableMark.SPACE))


def method_label(method: Method) -> DisplayText:
    styles = runtime_settings().presentation.methods
    return styles[method].label if method in styles else readable(method)


def dataset_label(dataset: Dataset) -> DisplayText:
    return runtime_settings().presentation.datasets.get(dataset, readable(dataset))


def measure_label(measure: Measure) -> DisplayText:
    return runtime_settings().presentation.measures.get(measure, readable(measure))


def csv_text(table: Table) -> TableText:
    target = StringIO()
    writer = csv.writer(target, lineterminator=TableMark.NEW_LINE)
    writer.writerow(table.header)
    writer.writerows(table.rows)
    return TableText(target.getvalue())


def _table(header: Iterable[TableColumn | Measure], rows: Iterable[Sequence[TableText]]) -> Table:
    return Table(tuple(map(TableText, header)), tuple(map(tuple, rows)))


def _exact(value: Measurement | Share | Spread | Kibibytes | Probability) -> TableText:
    return TableText(repr(value))


def _cell_texts(cell: Cell) -> list[TableText]:
    return [TableText(cell.dataset), TableText(f"{cell.labels}")]


def _treatment_texts(treatment: Treatment) -> list[TableText]:
    return [TableText(treatment.method), TableText(treatment.condition)]


def _interval_texts(interval: Interval | None) -> list[TableText]:
    if interval is None:
        return [TableText(TableMark.EMPTY)] * 2
    return [_exact(interval.lower), _exact(interval.upper)]


def _placed(outcome: RunOutcome) -> tuple[Cell, Treatment]:
    return Cell(outcome.dataset, outcome.labels), _treatment(outcome)


def _place_texts(outcome: RunOutcome) -> list[TableText]:
    return [
        *_cell_texts(Cell(outcome.dataset, outcome.labels)),
        *reversed(_treatment_texts(_treatment(outcome))),
    ]


def _treatment(outcome: RunOutcome) -> Treatment:
    return Treatment(outcome.method, outcome.condition)


def _place_columns() -> list[TableColumn]:
    return [TableColumn.DATASET, TableColumn.LABELS, TableColumn.CONDITION, TableColumn.METHOD]


def _run_measurements(outcome: RunOutcome) -> list[TableText]:
    values = measured(outcome)
    return [_exact(values[measure]) for measure in Measure]


def runs_table(outcomes: Sequence[RunOutcome]) -> Table:
    return _table(
        [
            *_place_columns(),
            TableColumn.SEED,
            TableColumn.DATA_DIGEST,
            TableColumn.PARTITION_DIGEST,
            TableColumn.SCALING,
            TableColumn.POOLING,
            TableColumn.PAYLOAD,
            *Measure,
        ],
        [
            [
                *_place_texts(outcome),
                TableText(f"{outcome.seed}"),
                TableText(outcome.sample.data),
                TableText(outcome.sample.partition),
                _exact(outcome.scaling),
                _exact(outcome.pooling),
                _exact(outcome.total_payload()),
                *_run_measurements(outcome),
            ]
            for outcome in outcomes
        ],
    )


def _mean_and_spread(outcomes: Sequence[RunOutcome], measure: Measure) -> TableText:
    values = np.array([measured(outcome)[measure] for outcome in outcomes], dtype=np.float64)
    deviation = seed_deviation(values)
    mean = f"{values.mean():.4f}"
    return TableText(mean if deviation is None else f"{mean} ± {deviation:.4f}")


def seed_summary_table(outcomes: Sequence[RunOutcome]) -> Table:
    rows: list[list[TableText]] = []
    for _, group in groupby(sorted(outcomes, key=_place_texts), key=_placed):
        members = tuple(group)
        spreads = [_mean_and_spread(members, measure) for measure in Measure]
        rows.append([*_place_texts(members[0]), TableText(f"{len(members)}"), *spreads])
    return _table([*_place_columns(), TableColumn.SEEDS, *Measure], rows)


@stage
def write_study_tables(scope: StudyScope, outcomes: Sequence[RunOutcome]) -> None:
    write_text(runs_table_path(scope.study), csv_text(runs_table(outcomes)))
    write_text(summary_table_path(scope.study), csv_text(seed_summary_table(outcomes)))
    record_study(scope, outcomes)


def summary_table(summaries: Sequence[CellSummary]) -> Table:
    columns = (
        TableColumn.MEASURE,
        TableColumn.SEEDS,
        TableColumn.MEAN,
        TableColumn.DEVIATION,
        TableColumn.LOWER,
        TableColumn.UPPER,
        TableColumn.RANK,
    )
    rows = [
        [
            *_cell_texts(item.cell),
            *reversed(_treatment_texts(item.treatment)),
            TableText(item.measure),
            TableText(f"{item.seeds}"),
            _exact(item.mean),
            TableText(TableMark.EMPTY) if item.deviation is None else _exact(item.deviation),
            *_interval_texts(item.interval),
            TableText(f"{item.rank:g}"),
        ]
        for item in summaries
    ]
    return _table([*_place_columns(), *columns], rows)


def overview_table(rows: Sequence[TreatmentOverview]) -> Table:
    columns = (TableColumn.CONDITION, TableColumn.METHOD, TableColumn.CELLS, TableColumn.RANK)
    return _table(
        [*columns, *Measure],
        [
            [
                *reversed(_treatment_texts(item.treatment)),
                TableText(f"{item.cells}"),
                _exact(Measurement(item.rank)),
                *[_exact(item.means[measure]) for measure in Measure],
            ]
            for item in rows
        ],
    )


def _contrast_columns() -> list[TableColumn]:
    return [
        TableColumn.REFERENCE,
        TableColumn.REFERENCE_CONDITION,
        TableColumn.COMPARATOR,
        TableColumn.COMPARATOR_CONDITION,
        TableColumn.MEASURE,
    ]


def _contrast_texts(item: Comparison | CellDifference) -> list[TableText]:
    return [
        *_treatment_texts(item.contrast.reference),
        *_treatment_texts(item.contrast.comparator),
        TableText(item.measure),
    ]


def _difference_columns() -> list[TableColumn]:
    return [TableColumn.REFERENCE_MEAN, TableColumn.COMPARATOR_MEAN, TableColumn.DIFFERENCE]


def _difference_texts(item: Comparison | CellDifference) -> list[TableText]:
    return [_exact(item.reference_mean), _exact(item.comparator_mean), _exact(item.difference)]


def cell_differences_table(differences: Sequence[CellDifference]) -> Table:
    columns = (
        TableColumn.DATASET,
        TableColumn.LABELS,
        TableColumn.SEEDS,
        *_difference_columns(),
        TableColumn.LOWER,
        TableColumn.UPPER,
        TableColumn.BETTER,
        TableColumn.WORSE,
    )
    rows = [
        [
            *_contrast_texts(item),
            *_cell_texts(item.cell),
            TableText(f"{item.seeds}"),
            *_difference_texts(item),
            *_interval_texts(item.interval),
            TableText(f"{item.better}"),
            TableText(f"{item.worse}"),
        ]
        for item in differences
    ]
    return _table([*_contrast_columns(), *columns], rows)


def comparisons_table(comparisons: Sequence[Comparison]) -> Table:
    columns = (
        TableColumn.CELLS,
        TableColumn.DATASET_BLOCKS,
        *_difference_columns(),
        TableColumn.OMIT_DATASET_MIN,
        TableColumn.OMIT_DATASET_MAX,
        TableColumn.BETTER,
        TableColumn.WORSE,
        TableColumn.SIGN_FLIP,
        TableColumn.SIGNED_RANK,
        TableColumn.ADJUSTED_SIGN_FLIP,
        TableColumn.ADJUSTED_SIGNED_RANK,
        TableColumn.FAMILY,
        TableColumn.SMALLEST_ADJUSTED,
        TableColumn.FINDING,
    )
    rows = [
        [
            *_contrast_texts(item),
            TableText(f"{item.cells}"),
            TableText(f"{item.blocks}"),
            *_difference_texts(item),
            *_interval_texts(item.leave_one_out),
            TableText(f"{item.better}"),
            TableText(f"{item.worse}"),
            _exact(item.sign_flip),
            _exact(item.signed_rank),
            _exact(item.adjusted_sign_flip),
            _exact(item.adjusted_signed_rank),
            TableText(f"{item.family}"),
            _exact(item.smallest_adjusted),
            TableText(item.finding),
        ]
        for item in comparisons
    ]
    return _table([*_contrast_columns(), *columns], rows)


def defense_table(report: DefenseReport) -> Table:
    limit = study_config().statistics.largest_clean_cost
    columns = (
        TableColumn.CONDITION,
        TableColumn.CELLS,
        TableColumn.DATASET_BLOCKS,
        TableColumn.GAIN_OVER_NO_DEFENSE,
        TableColumn.DEFENSE_FINDING,
        TableColumn.GAIN_OVER_WEIGHTS,
        TableColumn.CHECK_FINDING,
        TableColumn.SMALLEST_ADJUSTED,
        TableColumn.CLEAN_COST,
        TableColumn.LARGEST_CLEAN_COST,
        TableColumn.FINDING,
    )
    rows = [
        [
            TableText(attack.condition),
            TableText(f"{attack.over_no_defense.cells}"),
            TableText(f"{attack.over_no_defense.blocks}"),
            _exact(attack.over_no_defense.difference),
            TableText(attack.over_no_defense.finding),
            _exact(attack.over_weights.difference),
            TableText(attack.over_weights.finding),
            _exact(attack.over_no_defense.smallest_adjusted),
            _exact(report.clean_cost),
            _exact(limit),
            TableText(report.clean_cost_finding),
        ]
        for attack in report.attacks
    ]
    return _table(columns, rows)


def deployment_table(deployments: Sequence[Deployment]) -> Table:
    columns = (
        TableColumn.DATASET,
        TableColumn.LABELS,
        TableColumn.MODEL_KIBIBYTES,
        TableColumn.SINGLE_FLOW_MICROSECONDS,
        TableColumn.BATCHED_FLOW_MICROSECONDS,
        TableColumn.PROCESSOR,
        TableColumn.DATA_DIGEST,
        TableColumn.PARTITION_DIGEST,
    )
    rows = [
        [
            TableText(item.dataset),
            TableText(f"{item.labels}"),
            _exact(item.model_size),
            TableText(f"{item.single_flow:.1f}"),
            TableText(f"{item.batched_flow:.1f}"),
            TableText(item.processor),
            TableText(item.sample.data),
            TableText(item.sample.partition),
        ]
        for item in deployments
    ]
    return _table(columns, rows)


def class_effects_table(comparisons: Sequence[ClassComparison]) -> Table:
    columns = (
        TableColumn.DATASET,
        TableColumn.LABELS,
        TableColumn.CONDITION,
        TableColumn.REFERENCE,
        TableColumn.COMPARATOR,
        TableColumn.SEEDS,
        TableColumn.CLASS,
        TableColumn.ROLE,
        TableColumn.SUPPORT_MIN,
        TableColumn.SUPPORT_MAX,
        TableColumn.F1_REFERENCE,
        TableColumn.F1_COMPARATOR,
        TableColumn.F1_CHANGE,
        TableColumn.LOWER,
        TableColumn.UPPER,
        TableColumn.RECALL_CHANGE,
        TableColumn.PRECISION_CHANGE,
        TableColumn.MISSED_CHANGE,
        TableColumn.MACRO_CONTRIBUTION,
        TableColumn.OMIT_CLASS,
    )
    rows = [
        [
            *_cell_texts(item.cell),
            TableText(item.contrast.reference.condition),
            TableText(item.contrast.reference.method),
            TableText(item.contrast.comparator.method),
            TableText(f"{item.seeds}"),
            TableText(effect.name),
            TableText(effect.role),
            TableText(f"{effect.least}"),
            TableText(f"{effect.most}"),
            _exact(effect.reference),
            _exact(effect.comparator),
            _exact(effect.difference),
            *_interval_texts(effect.interval),
            _exact(effect.recall),
            TableText(TableMark.EMPTY) if effect.precision is None else _exact(effect.precision),
            TableText(TableMark.EMPTY) if effect.missed is None else _exact(effect.missed),
            _exact(Measurement(effect.difference / len(item.effects))),
            _exact(item.without(effect)),
        ]
        for item in comparisons
        for effect in item.effects
    ]
    return _table(columns, rows)
