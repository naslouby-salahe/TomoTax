from dataclasses import replace

import pytest

from tests.support.outcomes import ATTACKED, small_study
from tests.support.workspace import change_presentation
from tomotax.evaluation.statistics import (
    Cell,
    cell_differences,
    group_runs,
    method_families,
    summarize_cells,
)
from tomotax.reporting.figures import (
    GainChart,
    attacks_chart,
    chart_latex,
    conditions_chart,
    false_positives_chart,
    gains_chart,
    labels_chart,
)
from tomotax.types import (
    Condition,
    ConditionName,
    Dataset,
    DisplayText,
    LabelCount,
    Measure,
    Measurement,
)

STANDARD = ConditionName(Condition.STANDARD)
SKEWED = ConditionName("skewed_mix")
RUNS = group_runs(small_study((STANDARD, SKEWED, ATTACKED)))
SUMMARIES = summarize_cells(RUNS)
CALM = [item for item in SUMMARIES if item.treatment.condition == STANDARD]


def test_macro_f1_is_drawn_against_the_label_counts() -> None:
    chart = labels_chart(CALM)
    assert chart is not None
    assert chart.steps == ("5", "10")
    (panel,) = chart.panels
    assert panel.title == "TON-IoT"
    assert panel.curves[0].across == (0, 1)
    assert panel.curves[0].up == pytest.approx((0.75, 0.75))
    assert labels_chart([item for item in CALM if item.cell.labels == LabelCount(5)]) is None


def test_false_positives_are_averaged_over_label_counts() -> None:
    chart = false_positives_chart(CALM, STANDARD)
    assert chart is not None
    first = chart.panels[0].curves[0]
    assert (first.across, first.up) == (pytest.approx((0.1,)), pytest.approx((0.75,)))
    assert not chart.is_joined()
    change_presentation("accuracy_methods", value=["tomotax"])
    assert false_positives_chart(CALM, STANDARD) is None


def test_conditions_keep_their_rows() -> None:
    chart = conditions_chart(SUMMARIES, (STANDARD, SKEWED))
    assert chart.rows == ("Standard", "Skewed mix")
    assert [round(place) for place in chart.panels[0].curves[0].up] == [0, 1]
    assert not chart.is_joined()


def test_attacks_are_measured_from_no_defense_without_attack() -> None:
    chart = attacks_chart(SUMMARIES, Dataset.TON_IOT)
    (panel,) = chart.panels
    assert panel.title == "Random labels"
    assert panel.curves[0].across == (0, 0.25)
    assert panel.curves[0].up == pytest.approx((0.03, 0.03))
    assert panel.curves[2].up == pytest.approx((0, 0))


def test_gains_and_losses_are_shown_for_each_cell() -> None:
    family = method_families(RUNS)[0]
    chart = gains_chart([cell_differences(RUNS, item, Measure.MACRO_F1) for item in family])
    assert chart.rows == ("Informative weights", "No defense", "Stacking")
    assert [cell.labels for cell in chart.cells] == [5, 10]
    assert chart.gains[0] == pytest.approx((1.5, 1.5))


def _is_balanced(text: str) -> bool:
    kept = text.replace(r"\{", "").replace(r"\}", "")
    return kept.count("{") == kept.count("}") and kept.count("[") == kept.count("]")


def test_curves_become_one_panel_for_each_attack_with_one_legend() -> None:
    chart = attacks_chart(SUMMARIES, Dataset.TON_IOT)
    text = chart_latex(chart)
    assert text == chart_latex(attacks_chart(SUMMARIES, Dataset.TON_IOT))
    assert _is_balanced(text)
    assert text.count(r"\nextgroupplot[") == len(chart.panels) == 1
    assert text.count(r"\addlegendentry") == text.count(r"\addplot[") == 3
    assert r"\definecolor{tomotax}{HTML}{257DE0}" in text
    assert "coordinates {(0.0000,0.0300) (0.2500,0.0300)};" in text
    assert "extra y ticks={0}" in text
    assert "only marks" not in text


def test_many_panels_fill_rows_and_name_the_height_once_for_each() -> None:
    chart = attacks_chart(SUMMARIES, Dataset.TON_IOT)
    text = chart_latex(replace(chart, panels=chart.panels * 5))
    assert "group size=4 by 2, yticklabels at=edge left" in text
    assert text.count("ylabel={Macro-F1 change}") == 2
    assert "group c1r2.south west" in text


def test_label_counts_are_named_on_the_axis() -> None:
    chart = labels_chart(CALM)
    assert chart is not None
    assert "xtick={0, 1}, xticklabels={{5}, {10}}," in chart_latex(chart)


def test_rows_are_points_without_a_line_and_with_escaped_names() -> None:
    chart = replace(
        conditions_chart(SUMMARIES, (STANDARD, SKEWED)),
        rows=(DisplayText("50% & more"), DisplayText("a, b")),
    )
    text = chart_latex(chart)
    assert _is_balanced(text)
    assert r"yticklabels={{50\% \& more}, {a, b}}," in text
    assert "y dir=reverse, ymin=-0.5, ymax=1.5" in text
    assert text.count(r"\addplot[forget plot, only marks") == 3


def test_a_method_without_points_keeps_its_legend_entry() -> None:
    chart = conditions_chart(SUMMARIES, (STANDARD, SKEWED))
    (panel,) = chart.panels
    empty = replace(panel, curves=(replace(panel.curves[0], across=(), up=()), *panel.curves[1:]))
    text = chart_latex(replace(chart, panels=(empty,)))
    assert text.count(r"\addlegendentry") == 3
    assert text.count(r"\addplot[") == 2


def test_gains_losses_and_missing_cells_look_different() -> None:
    datasets = (Dataset.TON_IOT, Dataset.CICIOT, Dataset.NBAIOT)
    cells = tuple(Cell(dataset, LabelCount(5)) for dataset in datasets)
    gains = (Measurement(2.5), Measurement(-20), None)
    text = chart_latex(GainChart(rows=(DisplayText("Stacking"),), cells=cells, gains=(gains,)))
    assert _is_balanced(text)
    filled = [line for line in text.splitlines() if "fill=" in line]
    assert ["gain!30!neutral" in filled[0], "loss!60!neutral" in filled[1]] == [True, True]
    assert [line.rpartition("{")[-1] for line in filled] == ["$+2.5$};", "$-20.0$};", "--};"]
    assert "fill=none" in filled[-1]
    assert text.count("5 labels") == 3


def test_a_dataset_is_named_once_below_its_label_counts() -> None:
    family = method_families(RUNS)[0]
    chart = gains_chart([cell_differences(RUNS, item, Measure.MACRO_F1) for item in family])
    text = chart_latex(chart)
    assert (text.count("{TON-IoT"), text.count("{10 labels")) == (1, 1)
