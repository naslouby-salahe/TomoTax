from dataclasses import replace
from typing import TYPE_CHECKING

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
    conditions_chart,
    draw_curves,
    draw_gains,
    false_positives_chart,
    gains_chart,
    labels_chart,
    render_chart,
)
from tomotax.reporting.tables import method_label
from tomotax.types import (
    Condition,
    ConditionName,
    Dataset,
    DisplayText,
    LabelCount,
    Measure,
    Measurement,
    VectorFormat,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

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


def _titles(figure: "Figure") -> list[str]:
    return [axis.get_title() for axis in figure.get_axes()]


def test_every_panel_is_drawn_beside_one_legend_for_all_methods() -> None:
    chart = attacks_chart(SUMMARIES, Dataset.TON_IOT)
    (axis,) = draw_curves(chart).get_axes()
    _, names = axis.get_legend_handles_labels()
    assert names[::-1] == [method_label(curve.method) for curve in chart.panels[0].curves]
    wide = draw_curves(replace(chart, panels=chart.panels * 5))
    assert _titles(wide) == ["Random labels"] * 5 + [""] * 3


def test_charts_with_steps_rows_and_missing_curves_can_be_drawn() -> None:
    steps = labels_chart(CALM)
    assert steps is not None
    rows = conditions_chart(SUMMARIES, (STANDARD, SKEWED))
    (panel,) = rows.panels
    empty = replace(panel, curves=(replace(panel.curves[0], across=(), up=()), *panel.curves[1:]))
    for chart in (steps, rows, replace(rows, panels=(empty,))):
        assert _titles(draw_curves(chart)) == ["TON-IoT"]


def test_the_same_chart_is_always_rendered_to_the_same_bytes() -> None:
    cells = tuple(Cell(dataset, LabelCount(5)) for dataset in Dataset)
    gains = (Measurement(2.5), Measurement(-20), None, Measurement(0))
    chart = GainChart(rows=(DisplayText("50% & more"),), cells=cells, gains=(gains,))
    for each in (chart, attacks_chart(SUMMARIES, Dataset.TON_IOT)):
        first = render_chart(each)
        assert first == render_chart(each)
        assert first[VectorFormat.PDF].startswith(b"%PDF-")
        assert b"<svg " in first[VectorFormat.SVG]


def test_gains_name_their_cells_and_values() -> None:
    family = method_families(RUNS)[0]
    chart = gains_chart([cell_differences(RUNS, item, Measure.MACRO_F1) for item in family])
    (axis,) = draw_gains(chart).get_axes()
    assert [label.get_text() for label in axis.get_xticklabels()] == [
        "5 labels",
        "10 labels\nTON-IoT",
    ]
    values = [f"{gain:+.1f}" for row in chart.gains for gain in row if gain is not None]
    assert [text.get_text() for text in axis.texts] == values
