import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import StringIO
from itertools import groupby

import numpy as np

from tomotax.config import runtime_settings, study_config
from tomotax.datasets.sites import SiteLayout
from tomotax.evaluation.metrics import RunOutcome, measured
from tomotax.evaluation.predictions import load_scores, rank_curve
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
from tomotax.experiment.inspection import InformationReport, SiteReport
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassIndex,
    ClassRole,
    ConditionName,
    CostFinding,
    Dataset,
    DisplayText,
    Finding,
    FlowCount,
    FlowMask,
    LatexMark,
    Measure,
    Measurement,
    Method,
    Probability,
    SeedCount,
    Share,
    Spread,
    TableColumn,
    TableMark,
    TableRow,
    TableText,
    TableValue,
)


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


def csv_text(rows: Sequence[TableRow]) -> TableText:
    target = StringIO()
    header = dict.fromkeys(column for row in rows for column in row)
    writer = csv.DictWriter(target, tuple(header), lineterminator=TableMark.NEW_LINE)
    writer.writeheader()
    writer.writerows(rows)
    return TableText(target.getvalue())


def _place(cell: Cell, treatment: Treatment) -> TableRow:
    return {
        TableColumn.DATASET: cell.dataset,
        TableColumn.LABELS: cell.labels,
        TableColumn.CONDITION: treatment.condition,
        TableColumn.METHOD: treatment.method,
    }


def _outcome_place(outcome: RunOutcome) -> TableRow:
    return _place(
        Cell(outcome.dataset, outcome.labels), Treatment(outcome.method, outcome.condition)
    )


@dataclass(frozen=True, slots=True)
class RankingTarget:
    name: TableText
    classes: tuple[ClassIndex, ...]


def _ranking_rows(outcome: RunOutcome) -> list[TableRow]:
    if outcome.score is None:
        return []
    trace = load_scores(outcome.score, outcome)
    indices = tuple(ClassIndex(index) for index in range(len(trace.names)))
    targets = [
        RankingTarget(TableText(f"class: {name}"), (index,))
        for name, index in zip(trace.names, indices, strict=True)
    ]
    targets.append(
        RankingTarget(
            TableText("malicious versus benign"),
            tuple(index for index in indices if index != outcome.evidence.benign),
        )
    )
    rows: list[TableRow] = []
    total = sum(sum(row) for row in outcome.evidence.confusion)
    for target in targets:
        curve = rank_curve(trace, target.classes)
        support = FlowCount(sum(sum(outcome.evidence.confusion[i]) for i in target.classes))
        rows.append(
            {
                **_outcome_place(outcome),
                TableColumn.SEED: outcome.seed,
                TableColumn.DATA_DIGEST: outcome.sample.data,
                TableColumn.PARTITION_DIGEST: outcome.sample.partition,
                TableColumn.SCORE_DIGEST: outcome.score.content,
                TableColumn.RANK_TARGET: target.name,
                TableColumn.POSITIVES: support,
                TableColumn.NEGATIVES: FlowCount(total - support),
                TableColumn.ROC_AUC: None if curve is None else curve.roc_auc,
                TableColumn.AVERAGE_PRECISION: None if curve is None else curve.average_precision,
            }
        )
    return rows


@step
def ranking_table(outcomes: Sequence[RunOutcome]) -> list[TableRow]:
    return [row for outcome in outcomes for row in _ranking_rows(outcome)]


def _operating_rows(outcome: RunOutcome) -> list[TableRow]:
    if outcome.score is None:
        return []
    trace = load_scores(outcome.score, outcome)
    benign = outcome.evidence.benign
    positive = tuple(index for index in range(len(trace.names)) if index != benign)
    scores = trace.probabilities[:, positive].sum(axis=1)
    truth: FlowMask = np.not_equal(trace.classes, benign)
    positives = truth.sum().item()
    negatives = len(truth) - positives
    rows: list[TableRow] = []
    for threshold in study_config().experiments.operating_thresholds:
        predicted: FlowMask = np.greater_equal(scores, threshold)
        true_positive = FlowCount(np.count_nonzero(np.logical_and(predicted, truth)).item())
        false_positive = FlowCount(
            np.count_nonzero(np.logical_and(predicted, np.logical_not(truth))).item()
        )
        called_positive = true_positive + false_positive
        rows.append(
            {
                **_outcome_place(outcome),
                TableColumn.SEED: outcome.seed,
                TableColumn.DATA_DIGEST: outcome.sample.data,
                TableColumn.PARTITION_DIGEST: outcome.sample.partition,
                TableColumn.SCORE_DIGEST: outcome.score.content,
                TableColumn.THRESHOLD: threshold,
                TableColumn.TRUE_POSITIVES: true_positive,
                TableColumn.FALSE_POSITIVES: false_positive,
                TableColumn.TRUE_NEGATIVES: FlowCount(negatives - false_positive),
                TableColumn.FALSE_NEGATIVES: FlowCount(positives - true_positive),
                TableColumn.TRUE_POSITIVE_RATE: Share(true_positive / positives),
                TableColumn.FALSE_POSITIVE_RATE: Share(false_positive / negatives),
                TableColumn.PRECISION: Share(true_positive / called_positive)
                if called_positive
                else None,
            }
        )
    return rows


@step
def operating_table(outcomes: Sequence[RunOutcome]) -> list[TableRow]:
    return [row for outcome in outcomes for row in _operating_rows(outcome)]


def _layout_place(layout: SiteLayout) -> TableRow:
    return {
        TableColumn.DATASET: layout.dataset,
        TableColumn.LABELS: layout.labels,
        TableColumn.CONDITION: layout.condition,
        TableColumn.SEED: layout.seed,
    }


def _measures(values: Mapping[Measure, TableValue]) -> TableRow:
    return dict(values.items())


def _bounds(interval: Interval | None) -> TableRow:
    return {
        TableColumn.LOWER: None if interval is None else interval.lower,
        TableColumn.UPPER: None if interval is None else interval.upper,
    }


def runs_table(outcomes: Sequence[RunOutcome]) -> list[TableRow]:
    return [
        {
            **_outcome_place(outcome),
            TableColumn.SEED: outcome.seed,
            TableColumn.DATA_DIGEST: outcome.sample.data,
            TableColumn.PARTITION_DIGEST: outcome.sample.partition,
            TableColumn.TEST_TRAINING_OVERLAP_EXCLUDED: outcome.test_exclusions.training_overlap,
            TableColumn.TEST_REPEATED_INPUT_CLASS_EXCLUDED: (
                outcome.test_exclusions.repeated_input_class
            ),
            TableColumn.SCALING: outcome.scaling,
            TableColumn.POOLING: outcome.pooling,
            TableColumn.PAYLOAD: outcome.total_payload(),
            **_measures(measured(outcome)),
        }
        for outcome in outcomes
    ]


def _mean_and_spread(outcomes: Sequence[RunOutcome], measure: Measure) -> TableText:
    values = np.array([measured(outcome)[measure] for outcome in outcomes], dtype=np.float64)
    deviation = seed_deviation(values)
    mean = f"{values.mean():.4f}"
    return TableText(mean if deviation is None else f"{mean} ± {deviation:.4f}")


def seed_summary_table(outcomes: Sequence[RunOutcome]) -> list[TableRow]:
    grouped: dict[Cell, dict[Treatment, list[RunOutcome]]] = {}
    for outcome in outcomes:
        treatments = grouped.setdefault(Cell(outcome.dataset, outcome.labels), {})
        treatment = Treatment(outcome.method, outcome.condition)
        treatments.setdefault(treatment, []).append(outcome)
    return [
        {
            **_place(cell, treatment),
            TableColumn.SEEDS: TableText(f"{len(members)}"),
            **_measures({measure: _mean_and_spread(members, measure) for measure in Measure}),
        }
        for cell, treatments in grouped.items()
        for treatment, members in treatments.items()
    ]


def summary_table(summaries: Sequence[CellSummary]) -> list[TableRow]:
    return [
        {
            **_place(item.cell, item.treatment),
            TableColumn.MEASURE: item.measure,
            TableColumn.SEEDS: item.seeds,
            TableColumn.MEAN: item.mean,
            TableColumn.DEVIATION: item.deviation,
            **_bounds(item.interval),
            TableColumn.RANK: item.rank,
        }
        for item in summaries
    ]


def overview_table(averages: Sequence[TreatmentOverview]) -> list[TableRow]:
    return [
        {
            TableColumn.CONDITION: item.treatment.condition,
            TableColumn.METHOD: item.treatment.method,
            TableColumn.CELLS: item.cells,
            TableColumn.RANK: item.rank,
            **_measures(item.means),
        }
        for item in averages
    ]


def _contrasted(item: Comparison | CellDifference) -> TableRow:
    return {
        TableColumn.REFERENCE: item.contrast.reference.method,
        TableColumn.REFERENCE_CONDITION: item.contrast.reference.condition,
        TableColumn.COMPARATOR: item.contrast.comparator.method,
        TableColumn.COMPARATOR_CONDITION: item.contrast.comparator.condition,
        TableColumn.MEASURE: item.measure,
        TableColumn.REFERENCE_MEAN: item.reference_mean,
        TableColumn.COMPARATOR_MEAN: item.comparator_mean,
        TableColumn.DIFFERENCE: item.difference,
        TableColumn.BETTER: item.better,
        TableColumn.WORSE: item.worse,
    }


def cell_differences_table(differences: Sequence[CellDifference]) -> list[TableRow]:
    return [
        {
            TableColumn.DATASET: item.cell.dataset,
            TableColumn.LABELS: item.cell.labels,
            TableColumn.SEEDS: item.seeds,
            **_contrasted(item),
            **_bounds(item.interval),
        }
        for item in differences
    ]


def comparisons_table(comparisons: Sequence[Comparison]) -> list[TableRow]:
    return [
        {
            **_contrasted(item),
            TableColumn.CELLS: item.cells,
            TableColumn.DATASET_BLOCKS: item.blocks,
            TableColumn.OMIT_DATASET_MIN: item.leave_one_out and item.leave_one_out.lower,
            TableColumn.OMIT_DATASET_MAX: item.leave_one_out and item.leave_one_out.upper,
            TableColumn.SIGN_FLIP: item.sign_flip,
            TableColumn.SIGNED_RANK: item.signed_rank,
            TableColumn.ADJUSTED_SIGN_FLIP: item.adjusted_sign_flip,
            TableColumn.ADJUSTED_SIGNED_RANK: item.adjusted_signed_rank,
            TableColumn.FAMILY: item.family,
            TableColumn.SMALLEST_ADJUSTED: item.smallest_adjusted,
            TableColumn.FINDING: item.finding,
        }
        for item in comparisons
    ]


def defense_table(report: DefenseReport) -> list[TableRow]:
    return [
        {
            TableColumn.CONDITION: attack.condition,
            TableColumn.CELLS: attack.over_no_defense.cells,
            TableColumn.DATASET_BLOCKS: attack.over_no_defense.blocks,
            TableColumn.GAIN_OVER_NO_DEFENSE: attack.over_no_defense.difference,
            TableColumn.DEFENSE_FINDING: attack.over_no_defense.finding,
            TableColumn.GAIN_OVER_WEIGHTS: attack.over_weights.difference,
            TableColumn.CHECK_FINDING: attack.over_weights.finding,
            TableColumn.SMALLEST_ADJUSTED: attack.over_no_defense.smallest_adjusted,
            TableColumn.CLEAN_COST: report.clean_cost,
            TableColumn.LARGEST_CLEAN_COST: study_config().statistics.largest_clean_cost,
            TableColumn.FINDING: report.clean_cost_finding,
        }
        for attack in report.attacks
    ]


def deployment_table(deployments: Sequence[Deployment]) -> list[TableRow]:
    return [
        {
            TableColumn.DATASET: item.dataset,
            TableColumn.LABELS: item.labels,
            TableColumn.MODEL_KIBIBYTES: item.model_size,
            TableColumn.SINGLE_FLOW_MICROSECONDS: item.single_flow,
            TableColumn.BATCHED_FLOW_MICROSECONDS: item.batched_flow,
            TableColumn.PROCESSOR: item.processor,
            TableColumn.DATA_DIGEST: item.sample.data,
            TableColumn.PARTITION_DIGEST: item.sample.partition,
        }
        for item in deployments
    ]


def class_effects_table(comparisons: Sequence[ClassComparison]) -> list[TableRow]:
    return [
        {
            TableColumn.DATASET: item.cell.dataset,
            TableColumn.LABELS: item.cell.labels,
            TableColumn.CONDITION: item.contrast.reference.condition,
            TableColumn.REFERENCE: item.contrast.reference.method,
            TableColumn.COMPARATOR: item.contrast.comparator.method,
            TableColumn.SEEDS: item.seeds,
            TableColumn.CLASS: effect.name,
            TableColumn.ROLE: effect.role,
            TableColumn.SUPPORT_MIN: effect.least,
            TableColumn.SUPPORT_MAX: effect.most,
            TableColumn.F1_REFERENCE: effect.reference,
            TableColumn.F1_COMPARATOR: effect.comparator,
            TableColumn.F1_CHANGE: effect.difference,
            **_bounds(effect.interval),
            TableColumn.RECALL_CHANGE: effect.recall,
            TableColumn.PRECISION_CHANGE: effect.precision,
            TableColumn.MISSED_CHANGE: effect.missed,
            TableColumn.MACRO_CONTRIBUTION: Measurement(effect.difference / len(item.effects)),
            TableColumn.OMIT_CLASS: item.without(effect),
        }
        for item in comparisons
        for effect in item.effects
    ]


def information_table(reports: Sequence[InformationReport]) -> list[TableRow]:
    return [
        {
            **_layout_place(report.layout),
            TableColumn.CLASS: found.name,
            TableColumn.INFORMATION: found.information,
            TableColumn.PRIOR_F1: found.prior_f1,
            TableColumn.FUSED_F1: found.fused_f1,
        }
        for report in reports
        for found in report.classes
    ]


def sites_table(reports: Sequence[SiteReport]) -> list[TableRow]:
    return [
        {
            **_layout_place(report.layout),
            TableColumn.PEERS: report.peers,
            TableColumn.CLASSES: report.classes,
            TableColumn.MAP_RANK: report.codes.rank,
            TableColumn.SMALLEST_DISTANCE: report.codes.smallest_distance,
            TableColumn.COLLISIONS: TableText(json.dumps(report.codes.collisions)),
            TableColumn.LOCAL_CELLS: report.coverage.retained_locally,
            TableColumn.DISPLACED_CELLS: report.coverage.displaced,
            TableColumn.RECOVERABLE_CLASSES: report.recoverable_classes,
            TableColumn.UNSHIFTED_GAP: report.unshifted_gap,
            TableColumn.BENIGN_SHARE: report.benign_share,
        }
        for report in reports
    ]


@dataclass(frozen=True, slots=True)
class PaperTable:
    caption: DisplayText
    header: tuple[DisplayText, ...]
    rows: tuple[tuple[DisplayText, ...], ...]


@dataclass(frozen=True, slots=True)
class SummaryGroup:
    cell: Cell
    condition: ConditionName


def escaped(text: DisplayText) -> TableText:
    marked = TableMark.EMPTY.join(
        rf"\{character}" if character in LatexMark.SPECIAL else character for character in text
    )
    return TableText(marked.replace(LatexMark.PLUS_MINUS, LatexMark.MATH_PLUS_MINUS))


def _latex_row(texts: Sequence[DisplayText]) -> TableText:
    return TableText(LatexMark.COLUMN.join(map(escaped, texts)) + LatexMark.ROW_END)


def latex_text(tables: Sequence[PaperTable]) -> TableText:
    return TableText(
        LatexMark.LINE_END.join(
            LatexMark.LINE_END.join(
                [
                    r"\begin{table*}[t]",
                    r"\centering",
                    r"\scriptsize\setlength{\tabcolsep}{3pt}",
                    rf"\caption{{{escaped(table.caption)}}}",
                    rf"\begin{{tabular}}{{l{'r' * (len(table.header) - 1)}}}",
                    r"\toprule",
                    _latex_row(table.header),
                    r"\midrule",
                    *map(_latex_row, table.rows),
                    r"\bottomrule",
                    r"\end{tabular}",
                    r"\end{table*}",
                ]
            )
            for table in tables
        )
        + LatexMark.LINE_END
    )


def condition_label(condition: ConditionName) -> DisplayText:
    return DisplayText(readable(condition).capitalize())


def _amount(value: Measurement | Spread, measure: Measure) -> DisplayText:
    is_size = measure is Measure.EXCHANGED_KIBIBYTES
    return DisplayText(f"{value:.0f}" if is_size else f"{value:.3f}")


def _probability(value: Probability) -> DisplayText:
    return DisplayText(f"{value:.3g}")


def _signed(value: Measurement) -> DisplayText:
    return DisplayText(f"${value:+.4f}$")


def overview_latex(rows: Sequence[TreatmentOverview]) -> TableText:
    header = tuple(map(DisplayText, ("Method", *map(measure_label, Measure), "Mean rank")))
    return latex_text(
        [
            PaperTable(
                DisplayText(
                    f"{condition_label(condition)}: mean over "
                    + f"{max(item.cells for item in members)} dataset and label-count cells. "
                    + "The rank is by Macro-F1 within each cell; 1 is best."
                ),
                header,
                tuple(
                    (
                        method_label(item.treatment.method),
                        *(_amount(item.means[measure], measure) for measure in Measure),
                        DisplayText(f"{item.rank:.2f}"),
                    )
                    for item in members
                ),
            )
            for condition, group in groupby(rows, key=lambda item: item.treatment.condition)
            for members in [tuple(group)]
        ]
    )


def _seed_text(item: CellSummary) -> DisplayText:
    mean = _amount(item.mean, item.measure)
    if item.deviation is None:
        return mean
    return DisplayText(f"{mean} {LatexMark.PLUS_MINUS} {_amount(item.deviation, item.measure)}")


def _interval_text(interval: Interval | None) -> DisplayText:
    if interval is None:
        return DisplayText(TableMark.EMPTY)
    return DisplayText(f"[{interval.lower:.3f}, {interval.upper:.3f}]")


def _confidence() -> DisplayText:
    return DisplayText(f"{study_config().statistics.confidence:.0%} bootstrap interval")


def _summary_group(item: CellSummary) -> SummaryGroup:
    return SummaryGroup(item.cell, item.treatment.condition)


def _summary_caption(group: SummaryGroup, seeds: SeedCount) -> DisplayText:
    return DisplayText(
        f"{dataset_label(group.cell.dataset)}, {group.cell.labels} labels per class, "
        + f"{readable(group.condition)}: mean {LatexMark.PLUS_MINUS} standard deviation over "
        + f"{seeds} seeds, with the {_confidence()} and rank of Macro-F1."
        + " Intervals over few seeds are too narrow."
    )


def summary_latex(summaries: Sequence[CellSummary]) -> TableText:
    tables: list[PaperTable] = []
    names = ("Method", *map(measure_label, Measure), "Interval", "Rank")
    header = tuple(map(DisplayText, names))
    for group, items in groupby(summaries, key=_summary_group):
        found: dict[Treatment, dict[Measure, CellSummary]] = {}
        for item in items:
            found.setdefault(item.treatment, {})[item.measure] = item
        rows = [
            (
                method_label(treatment.method),
                *(_seed_text(measures[measure]) for measure in Measure),
                _interval_text(measures[Measure.MACRO_F1].interval),
                DisplayText(f"{measures[Measure.MACRO_F1].rank:g}"),
            )
            for treatment, measures in found.items()
        ]
        seeds = min(item[Measure.MACRO_F1].seeds for item in found.values())
        tables.append(PaperTable(_summary_caption(group, seeds), header, tuple(rows)))
    return latex_text(tables)


def _finding_text(finding: Finding) -> DisplayText:
    return DisplayText(readable(finding).capitalize())


def _comparison_row(item: Comparison, name: DisplayText) -> tuple[DisplayText, ...]:
    return (
        name,
        _amount(item.reference_mean, item.measure),
        _amount(item.comparator_mean, item.measure),
        _signed(item.difference),
        DisplayText(f"{item.better}"),
        DisplayText(f"{item.worse}"),
        DisplayText(f"{item.cells}"),
        _probability(item.adjusted_sign_flip),
        _probability(item.adjusted_signed_rank),
        _finding_text(item.finding),
    )


def _reach_note(comparisons: Sequence[Comparison]) -> DisplayText:
    blocks = max(item.blocks for item in comparisons)
    floor = min(item.smallest_adjusted for item in comparisons)
    first = comparisons[0]
    settings = study_config().statistics
    note = (
        f"Two-sided sign-flip and signed-rank tests on dataset totals, Holm over {first.family} "
        + "comparisons per family. All label budgets within a dataset change sign together. "
        + f"Maximum dataset count = {blocks}. The lower bound on adjusted sign-flip p-values "
        + f"after excluding tied dataset totals is {_probability(floor)}"
    )
    if floor > settings.significance:
        return DisplayText(
            f"{note}, so no sign-flip test can be significant at {settings.significance}."
        )
    return DisplayText(f"{note}.")


def comparisons_latex(families: Sequence[Sequence[Comparison]]) -> TableText:
    counted = ("Better in", "Worse in", "Cells tested")
    columns = ("Mean", "Difference", *counted, "Sign flip", "Signed rank", "Result")
    tables: list[PaperTable] = []
    for family in families:
        first = max(family, key=lambda item: item.blocks)
        reference = first.contrast.reference
        is_same_condition = reference.condition == first.contrast.comparator.condition
        rows = [
            _comparison_row(
                item,
                method_label(item.contrast.comparator.method)
                if is_same_condition
                else condition_label(item.contrast.comparator.condition),
            )
            for item in family
        ]
        caption = DisplayText(
            f"{measure_label(first.measure)}, {readable(reference.condition)}: "
            + f"{method_label(reference.method)} minus each compared run. {_reach_note(family)}"
        )
        header = ("Compared", method_label(reference.method), *columns)
        tables.append(PaperTable(caption, tuple(map(DisplayText, header)), tuple(rows)))
    return latex_text(tables)


@step
def defense_latex(report: DefenseReport) -> TableText:
    comparisons = [
        comparison
        for attack in report.attacks
        for comparison in (attack.over_no_defense, attack.over_weights)
    ]
    limit = study_config().statistics.largest_clean_cost
    columns = ("Attack", "Cells", "Over no defense", "Adjusted p", "Defense helps")
    check = ("Over informative weights", "Adjusted p of the check", "Check helps")
    return latex_text(
        [
            PaperTable(
                DisplayText(
                    "Macro-F1 gain of the full defense under each attack, averaged over its "
                    + f"cohorts. Without attack the defense costs {report.clean_cost:+.4f}, "
                    + f"{readable(report.clean_cost_finding)} of {limit:g}. "
                    + _reach_note(comparisons)
                ),
                tuple(map(DisplayText, (*columns, *check))),
                tuple(
                    (
                        condition_label(attack.condition),
                        DisplayText(f"{attack.over_no_defense.cells}"),
                        _signed(attack.over_no_defense.difference),
                        _probability(attack.over_no_defense.adjusted_sign_flip),
                        _finding_text(attack.over_no_defense.finding),
                        _signed(attack.over_weights.difference),
                        _probability(attack.over_weights.adjusted_sign_flip),
                        _finding_text(attack.over_weights.finding),
                    )
                    for attack in report.attacks
                ),
            )
        ]
    )


def deployment_latex(deployments: Sequence[Deployment]) -> TableText:
    processors = sorted({item.processor for item in deployments})
    columns = ("Dataset", "Labels", "Model KiB", "One flow (us)", "Batched flow (us)")
    return latex_text(
        [
            PaperTable(
                DisplayText(
                    "Size of the compact TomoTax model and its time for each flow on one thread of "
                    + f"{', '.join(processors)}. One flow is the median of single calls; a batched "
                    + "flow is the time for the whole test set divided by its flows."
                ),
                tuple(map(DisplayText, columns)),
                tuple(
                    (
                        dataset_label(item.dataset),
                        DisplayText(f"{item.labels}"),
                        DisplayText(f"{item.model_size:.0f}"),
                        DisplayText(f"{item.single_flow:.1f}"),
                        DisplayText(f"{item.batched_flow:.1f}"),
                    )
                    for item in deployments
                ),
            )
        ]
    )


def _class_row(item: ClassComparison) -> tuple[DisplayText, ...]:
    tolerance = study_config().statistics.tie_tolerance
    gains = sum(effect.difference > tolerance for effect in item.effects)
    losses = sum(effect.difference < -tolerance for effect in item.effects)
    omitted = [item.without(effect) for effect in item.effects]
    attacks = [effect for effect in item.effects if effect.role is not ClassRole.BENIGN]
    worst = min(attacks, key=lambda effect: (effect.recall, effect.name))
    return (
        method_label(item.contrast.comparator.method),
        _signed(item.macro_change()),
        DisplayText(f"{gains}"),
        DisplayText(f"{losses}"),
        _signed(min(omitted)),
        _signed(max(omitted)),
        DisplayText(worst.name),
        _signed(worst.recall),
    )


def class_effects_latex(comparisons: Sequence[ClassComparison]) -> TableText:
    grouped: dict[SummaryGroup, list[ClassComparison]] = {}
    for item in comparisons:
        group = SummaryGroup(item.cell, item.contrast.reference.condition)
        grouped.setdefault(group, []).append(item)
    columns = (
        "Alternative",
        "Macro F1 change",
        "Gains",
        "Losses",
        "Min",
        "Max",
        "Attack class",
        "Recall change",
    )
    tables: list[PaperTable] = []
    for group, members in grouped.items():
        first = members[0]
        caption = DisplayText(
            f"{dataset_label(group.cell.dataset)}, {group.cell.labels} labels per class, "
            + f"{readable(group.condition)}. {method_label(first.contrast.reference.method)} "
            + f"minus each alternative. Paired seeds = {first.seeds}. Gains and losses count "
            + "classes by F1. Min and max omit one class term at a time with decisions fixed. "
            + "The last columns show the lowest attack recall change."
        )
        tables.append(
            PaperTable(caption, tuple(map(DisplayText, columns)), tuple(map(_class_row, members)))
        )
    return latex_text(tables)
