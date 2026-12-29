from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING

import numpy as np

from tomotax.config import MethodStyle, runtime_settings
from tomotax.evaluation.metrics import attacked_cohort
from tomotax.evaluation.statistics import Cell, CellDifference, CellSummary, Treatment, mean_of
from tomotax.paths import figure_style_path
from tomotax.reporting.tables import condition_label, dataset_label, measure_label, method_label
from tomotax.runtime.logs import step
from tomotax.types import (
    Alignment,
    Condition,
    ConditionName,
    Dataset,
    DisplayText,
    FigureBytes,
    Measure,
    Measurement,
    Method,
    Share,
    SiteCount,
    TableMark,
    Unit,
    VectorFormat,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


@dataclass(frozen=True, slots=True)
class Curve:
    method: Method
    across: tuple[Measurement, ...]
    up: tuple[Measurement, ...]


@dataclass(frozen=True, slots=True)
class Panel:
    title: DisplayText
    curves: tuple[Curve, ...]


@dataclass(frozen=True, slots=True)
class CurveChart:
    panels: tuple[Panel, ...]
    across: DisplayText
    up: DisplayText
    baseline: Measurement | None
    steps: tuple[DisplayText, ...]
    rows: tuple[DisplayText, ...]

    def is_joined(self) -> bool:
        is_repeated = any(len(curve.up) > 1 for panel in self.panels for curve in panel.curves)
        return is_repeated and not self.rows


@dataclass(frozen=True, slots=True)
class GainChart:
    rows: tuple[DisplayText, ...]
    cells: tuple[Cell, ...]
    gains: tuple[tuple[Measurement | None, ...], ...]


def _datasets(summaries: Sequence[CellSummary]) -> tuple[Dataset, ...]:
    return tuple(dict.fromkeys(item.cell.dataset for item in summaries))


def _shown(methods: Sequence[Method], summaries: Sequence[CellSummary]) -> tuple[Method, ...]:
    present = {item.treatment.method for item in summaries}
    return tuple(method for method in methods if method in present)


def _dataset_means(
    summaries: Sequence[CellSummary], dataset: Dataset, measure: Measure
) -> dict[Treatment, Measurement]:
    found: dict[Treatment, list[Measurement]] = {}
    for item in summaries:
        if item.cell.dataset is dataset and item.measure is measure:
            found.setdefault(item.treatment, []).append(item.mean)
    return {treatment: mean_of(values) for treatment, values in found.items()}


def labels_chart(summaries: Sequence[CellSummary]) -> CurveChart | None:
    counts = sorted({item.cell.labels for item in summaries})
    if len(counts) == 1:
        return None
    panels: list[Panel] = []
    for dataset in _datasets(summaries):
        curves: list[Curve] = []
        for method in _shown(runtime_settings().presentation.accuracy_methods, summaries):
            scores = {
                Measurement(counts.index(item.cell.labels)): item.mean
                for item in summaries
                if (item.cell.dataset, item.treatment.method, item.measure)
                == (dataset, method, Measure.MACRO_F1)
            }
            places = tuple(sorted(scores))
            curves.append(Curve(method, places, tuple(scores[place] for place in places)))
        panels.append(Panel(dataset_label(dataset), tuple(curves)))
    return CurveChart(
        panels=tuple(panels),
        across=DisplayText("Labels per class"),
        up=measure_label(Measure.MACRO_F1),
        baseline=None,
        steps=tuple(DisplayText(f"{count}") for count in counts),
        rows=(),
    )


def false_positives_chart(
    summaries: Sequence[CellSummary], condition: ConditionName
) -> CurveChart | None:
    methods = _shown(runtime_settings().presentation.accuracy_methods, summaries)
    if len(methods) == 1:
        return None
    panels: list[Panel] = []
    for dataset in _datasets(summaries):
        scores = _dataset_means(summaries, dataset, Measure.MACRO_F1)
        alarms = _dataset_means(summaries, dataset, Measure.BENIGN_FALSE_POSITIVE_RATE)
        treatments = [Treatment(method, condition) for method in methods]
        curves = [
            Curve(treatment.method, (alarms[treatment],), (scores[treatment],))
            for treatment in treatments
            if treatment in scores
        ]
        panels.append(Panel(dataset_label(dataset), tuple(curves)))
    return CurveChart(
        panels=tuple(panels),
        across=DisplayText("Benign false positive rate, mean over label counts"),
        up=measure_label(Measure.MACRO_F1),
        baseline=None,
        steps=(),
        rows=(),
    )


def conditions_chart(
    summaries: Sequence[CellSummary], conditions: Sequence[ConditionName]
) -> CurveChart:
    methods = _shown(runtime_settings().presentation.condition_methods, summaries)
    spacing = runtime_settings().presentation.figures.row_spread / len(methods)
    panels: list[Panel] = []
    for dataset in _datasets(summaries):
        scores = _dataset_means(summaries, dataset, Measure.MACRO_F1)
        curves: list[Curve] = []
        for position, method in enumerate(methods):
            offset = (position - (len(methods) - 1) / 2) * spacing
            points = {
                Measurement(row + offset): scores[Treatment(method, condition)]
                for row, condition in enumerate(conditions)
                if Treatment(method, condition) in scores
            }
            curves.append(Curve(method, tuple(points.values()), tuple(points)))
        panels.append(Panel(dataset_label(dataset), tuple(curves)))
    return CurveChart(
        panels=tuple(panels),
        across=measure_label(Measure.MACRO_F1),
        up=DisplayText(TableMark.EMPTY),
        baseline=None,
        steps=(),
        rows=tuple(map(condition_label, conditions)),
    )


def _without_attack(
    scores: Mapping[Treatment, Measurement], method: Method, peers: SiteCount
) -> Measurement:
    usual = Treatment(method, ConditionName(Condition.STANDARD))
    return scores.get(Treatment(method, ConditionName(f"{peers} peers")), scores[usual])


def _attack_curve(
    scores: Mapping[Treatment, Measurement], method: Method, attack: ConditionName
) -> Curve:
    changes: dict[Share, list[Measurement]] = {}
    for treatment, score in scores.items():
        cohort = attacked_cohort(treatment.condition)
        if cohort is None or (treatment.method, cohort.attack) != (method, attack):
            continue
        baseline = _without_attack(scores, Method.NO_DEFENSE, cohort.peers)
        clean = _without_attack(scores, method, cohort.peers)
        changes.setdefault(Share(0), []).append(Measurement(clean - baseline))
        changes.setdefault(cohort.dishonest_share(), []).append(Measurement(score - baseline))
    shares = sorted(changes)
    return Curve(
        method, tuple(map(Measurement, shares)), tuple(mean_of(changes[share]) for share in shares)
    )


def attacks_chart(summaries: Sequence[CellSummary], dataset: Dataset) -> CurveChart:
    scores = _dataset_means(summaries, dataset, Measure.MACRO_F1)
    cohorts = [attacked_cohort(treatment.condition) for treatment in scores]
    attacks = dict.fromkeys(cohort.attack for cohort in cohorts if cohort is not None)
    methods = _shown(runtime_settings().presentation.condition_methods, summaries)
    return CurveChart(
        panels=tuple(
            Panel(
                condition_label(attack),
                tuple(_attack_curve(scores, method, attack) for method in methods),
            )
            for attack in attacks
        ),
        across=DisplayText(
            f"Share of dishonest peers, {dataset_label(dataset)}. "
            + "Macro-F1 change is counted from no defense without attack"
        ),
        up=DisplayText("Macro-F1 change"),
        baseline=Measurement(0),
        steps=(),
        rows=(),
    )


def gains_chart(family: Sequence[Sequence[CellDifference]]) -> GainChart:
    cells = tuple(dict.fromkeys(item.cell for items in family for item in items))
    gains: list[tuple[Measurement | None, ...]] = []
    for items in family:
        points = {item.cell: Measurement(item.difference * Unit.POINTS) for item in items}
        gains.append(tuple(points.get(cell) for cell in cells))
    return GainChart(
        rows=tuple(method_label(item.contrast.comparator.method) for item, *_ in family),
        cells=cells,
        gains=tuple(gains),
    )


def _method_style(method: Method) -> MethodStyle:
    presentation = runtime_settings().presentation
    return presentation.methods.get(method, presentation.other_method)


def _draw_panel(axis: Axes, panel: Panel, chart: CurveChart) -> None:
    axis.set_title(panel.title)
    for curve in reversed(panel.curves):
        look = _method_style(curve.method)
        axis.plot(
            curve.across,
            curve.up,
            color=look.color,
            marker=look.marker,
            linestyle=look.line if chart.is_joined() else "none",
            label=method_label(curve.method),
        )
    if chart.steps:
        axis.set_xticks(range(len(chart.steps)), chart.steps)
    if chart.rows:
        axis.set_yticks(range(len(chart.rows)), chart.rows)
        axis.set_ylim(len(chart.rows) - 1 / 2, -1 / 2)
    if chart.baseline is not None:
        axis.axhline(chart.baseline, color="black", zorder=1)


def draw_curves(chart: CurveChart) -> Figure:
    from matplotlib.figure import Figure

    settings = runtime_settings().presentation.figures
    columns = min(len(chart.panels), settings.panels_per_row)
    rows = math.ceil(len(chart.panels) / columns)
    is_wide = columns > settings.narrow_panels
    width = settings.text_width if is_wide else settings.column_width
    height = settings.panel_height + len(chart.rows) * settings.row_height
    figure = Figure(figsize=(width, rows * height), layout="constrained")
    _ = figure.subplots(rows, columns, sharey=len(chart.rows) > 0 or chart.baseline is not None)
    axes = figure.get_axes()
    for axis, panel in zip(axes, chart.panels, strict=False):
        _draw_panel(axis, panel, chart)
    for axis in axes[len(chart.panels) :]:
        axis.set_axis_off()
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(
        handles[::-1],
        names[::-1],
        loc="outside upper center",
        ncols=settings.panels_per_row if is_wide else settings.narrow_panels,
    )
    figure.supxlabel(chart.across)
    figure.supylabel(chart.up)
    return figure


def _cell_names(cells: Sequence[Cell]) -> list[DisplayText]:
    names: list[DisplayText] = []
    for dataset in dict.fromkeys(cell.dataset for cell in cells):
        labels = [cell.labels for cell in cells if cell.dataset is dataset]
        for position, count in enumerate(labels):
            owner = f"\n{dataset_label(dataset)}" if position == len(labels) // 2 else ""
            names.append(DisplayText(f"{count} labels{owner}"))
    return names


def draw_gains(chart: GainChart) -> Figure:
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    settings = runtime_settings().presentation.figures
    is_wide = len(chart.cells) > settings.panels_per_row
    width = settings.text_width if is_wide else settings.column_width
    figure = Figure(
        figsize=(width, settings.panel_height + len(chart.rows) * settings.row_height),
        layout="constrained",
    )
    _ = figure.subplots()
    (axis,) = figure.get_axes()
    shades = LinearSegmentedColormap.from_list(
        "gains", [settings.loss, settings.neutral, settings.gain]
    )
    values = np.array(chart.gains, dtype=np.float64)
    limit = settings.full_shade_points
    shown = np.ma.masked_invalid(np.clip(values, -limit, limit))
    axis.pcolormesh(shown, cmap=shades, vmin=-2 * limit, vmax=2 * limit)
    for row, gains in enumerate(chart.gains):
        for column, gain in enumerate(gains):
            text = "-" if gain is None else f"{gain:+.1f}"
            axis.text(column + 1 / 2, row + 1 / 2, text, ha=Alignment.CENTER, va=Alignment.CENTER)
    axis.set_yticks([row + 1 / 2 for row in range(len(chart.rows))], chart.rows)
    names = _cell_names(chart.cells)
    axis.set_xticks([column + 1 / 2 for column in range(len(names))], names)
    axis.invert_yaxis()
    axis.grid(visible=False)
    axis.set_xlabel("Macro-F1 points: TomoTax minus the method in the row")
    return figure


@step
def render_chart(chart: CurveChart | GainChart) -> dict[VectorFormat, FigureBytes]:
    from matplotlib import style

    rendered: dict[VectorFormat, FigureBytes] = {}
    with style.context(figure_style_path()):
        figure = draw_gains(chart) if isinstance(chart, GainChart) else draw_curves(chart)
        for extension, timestamp in (
            (VectorFormat.PDF, "CreationDate"),
            (VectorFormat.SVG, "Date"),
        ):
            target = BytesIO()
            figure.savefig(target, format=extension, metadata={timestamp: None})
            rendered[extension] = FigureBytes(target.getvalue())
            figure.set_layout_engine("none")
    return rendered
