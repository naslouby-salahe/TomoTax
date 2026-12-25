import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby

from tomotax.config import MethodStyle, runtime_settings
from tomotax.evaluation.outcomes import attacked_cohort
from tomotax.evaluation.statistics import Cell, CellDifference, CellSummary, Treatment, mean_of
from tomotax.reporting.latex import condition_label, escaped
from tomotax.reporting.tables import dataset_label, measure_label, method_label
from tomotax.runtime.logs import step
from tomotax.types import (
    Condition,
    ConditionName,
    Dataset,
    DisplayText,
    FigureColor,
    FigureLength,
    LatexMark,
    Measure,
    Measurement,
    Method,
    PanelCount,
    Shade,
    Share,
    SiteCount,
    TableMark,
    TableText,
    Unit,
)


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

    def has_shared_scale(self) -> bool:
        return len(self.rows) > 0 or self.baseline is not None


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
                counts.index(item.cell.labels): item.mean
                for item in summaries
                if (item.cell.dataset, item.treatment.method, item.measure)
                == (dataset, method, Measure.MACRO_F1)
            }
            places = tuple(map(Measurement, sorted(scores)))
            curves.append(Curve(method, places, tuple(scores[place] for place in sorted(scores))))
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


def _joined_lines(lines: Sequence[TableText]) -> TableText:
    return TableText(LatexMark.LINE_END.join(lines))


def _listed(names: Sequence[DisplayText]) -> TableText:
    return TableText(LatexMark.LIST.join(f"{{{escaped(name)}}}" for name in names))


def _places(count: PanelCount) -> TableText:
    return TableText(LatexMark.LIST.join(f"{place}" for place in range(count)))


def _color(name: DisplayText | Method | Shade, color: FigureColor) -> TableText:
    return TableText(rf"\definecolor{{{name}}}{{HTML}}{{{color.lstrip(LatexMark.COLOR).upper()}}}")


def _shown_methods(chart: CurveChart) -> tuple[Method, ...]:
    return tuple(dict.fromkeys(curve.method for panel in chart.panels for curve in panel.curves))


@dataclass(frozen=True, slots=True)
class PanelGrid:
    columns: PanelCount
    rows: PanelCount
    width: FigureLength
    height: FigureLength
    gap: FigureLength
    legend_columns: PanelCount

    def centre(self) -> FigureLength:
        return FigureLength((self.columns * self.width + (self.columns - 1) * self.gap) / 2)


def _panel_grid(chart: CurveChart) -> PanelGrid:
    settings = runtime_settings().presentation.figures
    columns = min(len(chart.panels), settings.panels_per_row)
    is_wide = columns > settings.narrow_panels
    gap = settings.shared_gap if chart.has_shared_scale() else settings.panel_gap
    room = settings.name_room if chart.rows else settings.tick_room
    total = settings.text_width if is_wide else settings.column_width
    height = settings.panel_height
    if chart.rows:
        height = FigureLength(len(chart.rows) * settings.row_height * 2)
    return PanelGrid(
        columns=PanelCount(columns),
        rows=PanelCount(math.ceil(len(chart.panels) / columns)),
        width=FigureLength((total - room - (columns - 1) * gap) / columns),
        height=height,
        gap=gap,
        legend_columns=settings.legend_columns if is_wide else settings.narrow_panels,
    )


def _curve_style(method: Method, chart: CurveChart) -> TableText:
    settings = runtime_settings().presentation.figures
    style = _method_style(method)
    joined = f"{style.line}, " if chart.is_joined() else "only marks, "
    return TableText(
        f"{joined}color={method}, mark={style.marker}, mark size={settings.marker_size}pt, "
        + f"line width={settings.line_width}pt, mark options={{solid, rotate={style.turn}}}"
    )


def _scale(chart: CurveChart) -> list[TableText]:
    found: list[TableText] = []
    margin = runtime_settings().presentation.figures.panel_margin
    if chart.steps:
        places = _places(PanelCount(len(chart.steps)))
        found.append(TableText(f"xtick={{{places}}}, xticklabels={{{_listed(chart.steps)}}},"))
    if chart.rows:
        places, last = _places(PanelCount(len(chart.rows))), len(chart.rows) - 1 / 2
        found += [
            TableText(f"ytick={{{places}}}, yticklabels={{{_listed(chart.rows)}}},"),
            TableText(f"y dir=reverse, ymin={-1 / 2}, ymax={last}, enlarge y limits=false,"),
        ]
    if chart.baseline is not None:
        heights = [up for panel in chart.panels for curve in panel.curves for up in curve.up]
        lowest, highest = min(*heights, chart.baseline), max(*heights, chart.baseline)
        spare = (highest - lowest) * margin
        found += [
            TableText(f"ymin={lowest - spare:.4f}, ymax={highest + spare:.4f},"),
            TableText("enlarge y limits=false,"),
            TableText(f"extra y ticks={{{chart.baseline:g}}}, extra y tick labels={{}},"),
            TableText("extra y tick style={grid=major, major grid style={ink}},"),
        ]
    return found


def _axis_options(chart: CurveChart, grid: PanelGrid) -> list[TableText]:
    settings = runtime_settings().presentation.figures
    sides = "yticklabels at=edge left, " if chart.has_shared_scale() else TableMark.EMPTY
    across = grid.centre() / grid.width
    above = 1 + settings.legend_gap / grid.height
    lines = (
        f"group style={{group size={grid.columns} by {grid.rows}, {sides}"
        + f"horizontal sep={grid.gap}in, vertical sep={settings.panel_drop}in}},",
        f"scale only axis, width={grid.width:.3f}in, height={grid.height:.3f}in,",
        f"axis x line*=bottom, axis y line*=left, axis line style={{ink, {_axis_width()}}},",
        "title style={text height=1.5ex, text depth=0.25ex, "
        + f"yshift=-{settings.title_drop}pt}},",
        f"tick align=outside, tick style={{ink, {_axis_width()}}},",
        f"grid=major, major grid style={{rule, {_axis_width()}}},",
        f"scaled ticks=false, enlargelimits={settings.panel_margin},",
        r"xticklabel={\pgfmathprintnumber[fixed]{\tick}},",
        r"yticklabel={\pgfmathprintnumber[fixed]{\tick}},",
        f"legend columns={grid.legend_columns}, legend cell align=left,",
        "legend style={draw=none, fill=none, anchor=south, "
        + f"column sep={settings.legend_space}pt, "
        + f"at={{(axis description cs:{across:.3f},{above:.3f})}}}},",
    )
    return [*map(TableText, lines), *_scale(chart)]


def _axis_width() -> TableText:
    return TableText(f"line width={runtime_settings().presentation.figures.axis_width}pt")


def _legend(chart: CurveChart) -> list[TableText]:
    return [
        TableText(
            rf"\addlegendimage{{{_curve_style(method, chart)}}}"
            + rf"\addlegendentry{{{escaped(method_label(method))}}}"
        )
        for method in _shown_methods(chart)
    ]


def _curve_lines(panel: Panel, chart: CurveChart) -> list[TableText]:
    return [
        TableText(
            rf"\addplot[forget plot, {_curve_style(curve.method, chart)}] coordinates {{"
            + TableMark.SPACE.join(
                f"({across:.4f},{up:.4f})"
                for across, up in zip(curve.across, curve.up, strict=True)
            )
            + "};"
        )
        for curve in reversed(panel.curves)
        if curve.up
    ]


def _curves_latex(chart: CurveChart) -> list[TableText]:
    settings = runtime_settings().presentation.figures
    grid = _panel_grid(chart)
    lines = [
        *(_color(method, _method_style(method).color) for method in _shown_methods(chart)),
        TableText(r"\begin{groupplot}["),
        *_axis_options(chart, grid),
        TableText("]"),
    ]
    for position, panel in enumerate(chart.panels):
        side = TableMark.EMPTY
        if position % grid.columns == 0:
            side = f", ylabel={{{escaped(chart.up)}}}"
        lines.append(TableText(rf"\nextgroupplot[title={{{escaped(panel.title)}}}{side}]"))
        if position == 0:
            lines += _legend(chart)
        lines += _curve_lines(panel, chart)
    return [
        *lines,
        TableText(r"\end{groupplot}"),
        TableText(
            rf"\node[anchor=north] at ([xshift={grid.centre():.3f}in, "
            + f"yshift=-{settings.label_drop}in]group c1r{grid.rows}.south west) "
            + f"{{{escaped(chart.across)}}};"
        ),
    ]


def _gain_fill(gain: Measurement) -> TableText:
    settings = runtime_settings().presentation.figures
    strength = min(abs(gain) / settings.full_shade_points, 1) * settings.shade_share
    side = Shade.GAIN if gain > 0 else Shade.LOSS
    return TableText(f"fill={side}!{strength * Unit.POINTS:.0f}!{Shade.NEUTRAL}")


def _gains_latex(chart: GainChart) -> list[TableText]:
    settings = runtime_settings().presentation.figures
    is_wide = len(chart.cells) > settings.panels_per_row
    total = settings.text_width if is_wide else settings.column_width
    height = settings.row_height
    width = FigureLength((total - settings.name_room) / len(chart.cells))
    size = f"minimum width={width:.3f}in, minimum height={height}in, inner sep=0pt"
    lines = [
        _color(name, color)
        for name, color in (
            (Shade.GAIN, settings.gain),
            (Shade.LOSS, settings.loss),
            (Shade.NEUTRAL, settings.neutral),
        )
    ]
    for row, (name, gains) in enumerate(zip(chart.rows, chart.gains, strict=True)):
        up = f"{-row * height:.3f}in"
        lines.append(TableText(rf"\node[anchor=east] at (0in,{up}) {{{escaped(name)}}};"))
        for column, gain in enumerate(gains):
            fill, text = TableText("fill=none"), "--"
            if gain is not None:
                fill, text = _gain_fill(gain), f"${gain:+.1f}$"
            across = f"{(column + 1 / 2) * width:.3f}in"
            lines.append(TableText(rf"\node[{size}, {fill}] at ({across},{up}) {{{text}}};"))
    return [*lines, *_cell_names(chart, width)]


def _name_below(name: DisplayText, across: FigureLength, down: FigureLength) -> TableText:
    return TableText(
        rf"\node[anchor=north] at ({across:.3f}in,-{down:.3f}in) {{{escaped(name)}\strut}};"
    )


def _cell_names(chart: GainChart, width: FigureLength) -> list[TableText]:
    settings = runtime_settings().presentation.figures
    down = (len(chart.rows) - 1 / 2) * settings.row_height
    lines = [
        _name_below(
            DisplayText(f"{cell.labels} labels"),
            FigureLength((column + 1 / 2) * width),
            FigureLength(down),
        )
        for column, cell in enumerate(chart.cells)
    ]
    start = 0
    for dataset, cells in groupby(chart.cells, key=lambda cell: cell.dataset):
        count = len(list(cells))
        middle = FigureLength((start + count / 2) * width)
        lines.append(
            _name_below(dataset_label(dataset), middle, FigureLength(down + settings.name_step))
        )
        start += count
    note = "Macro-F1 points: TomoTax minus the method in the row. A dash marks a missing cell."
    middle = FigureLength(len(chart.cells) * width / 2)
    below = FigureLength(down + settings.name_step * 2)
    return [*lines, _name_below(DisplayText(note), middle, below)]


@step
def chart_latex(chart: CurveChart | GainChart) -> TableText:
    settings = runtime_settings().presentation.figures
    font = rf"\fontsize{{{settings.font_size}}}{{{settings.line_spacing}}}\selectfont"
    body = _gains_latex(chart) if isinstance(chart, GainChart) else _curves_latex(chart)
    return _joined_lines(
        [
            TableText(r"% Needs \usepackage{pgfplots} and \usepgfplotslibrary{groupplots}."),
            TableText(rf"\begin{{tikzpicture}}[font={font}]"),
            _color(DisplayText("ink"), settings.ink),
            _color(DisplayText("rule"), settings.grid),
            TableText(r"\color{ink}"),
            *body,
            TableText(r"\end{tikzpicture}"),
            TableText(TableMark.EMPTY),
        ]
    )
