from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby

from tomotax.config import study_config
from tomotax.evaluation.statistics import (
    Cell,
    CellSummary,
    ClassComparison,
    Comparison,
    DefenseReport,
    Interval,
    Treatment,
    TreatmentOverview,
)
from tomotax.experiment.deployment import Deployment
from tomotax.reporting.tables import dataset_label, measure_label, method_label, readable
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassRole,
    ConditionName,
    DisplayText,
    Finding,
    LatexMark,
    Measure,
    Measurement,
    Probability,
    SeedCount,
    Spread,
    TableMark,
    TableText,
)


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
