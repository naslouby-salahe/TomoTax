from collections.abc import Iterator, Sequence

from tomotax.evaluation.outcomes import attacked_cohort
from tomotax.evaluation.statistics import (
    CellSummary,
    Comparison,
    StudyRuns,
    cell_differences,
    class_comparisons,
    compare_family,
    condition_family,
    group_runs,
    judge_defense,
    method_families,
    overview,
    summarize_cells,
)
from tomotax.paths import figure_file, publication_files, published_figure, published_file
from tomotax.reporting.figures import (
    CurveChart,
    GainChart,
    attacks_chart,
    chart_latex,
    conditions_chart,
    false_positives_chart,
    gains_chart,
    labels_chart,
)
from tomotax.reporting.latex import (
    class_effects_latex,
    comparisons_latex,
    defense_latex,
    deployment_latex,
    overview_latex,
    summary_latex,
)
from tomotax.reporting.records import (
    StudyRecord,
    check_other_publications,
    load_studies,
    record_publication,
)
from tomotax.reporting.tables import (
    cell_differences_table,
    class_effects_table,
    comparisons_table,
    csv_text,
    defense_table,
    deployment_table,
    overview_table,
    runs_table,
    summary_table,
)
from tomotax.reporting.vectors import render_figures
from tomotax.runtime.logs import stage
from tomotax.runtime.storage import remove_files, write_figure, write_text
from tomotax.types import (
    DataIntegrityError,
    FigureName,
    FigureOutput,
    FileName,
    Measure,
    PublishedFile,
    Study,
    TableText,
)


def _tested_measures() -> tuple[Measure, ...]:
    return tuple(measure for measure in Measure if measure is not Measure.EXCHANGED_KIBIBYTES)


def _comparison_texts(runs: StudyRuns) -> dict[PublishedFile, TableText]:
    families = method_families(runs)
    methods = [
        compare_family(runs, family, measure)
        for family in families
        for measure in _tested_measures()
    ]
    differences = [
        item
        for family in families
        for contrast in family
        for measure in Measure
        for item in cell_differences(runs, contrast, measure)
    ]
    texts = {PublishedFile.CELL_DIFFERENCES: csv_text(cell_differences_table(differences))}
    if methods:
        texts[PublishedFile.COMPARISONS] = csv_text(comparisons_table(_joined(methods)))
        texts[PublishedFile.COMPARISONS_LATEX] = comparisons_latex(methods)
    changed = condition_family(runs)
    if changed:
        conditions = [compare_family(runs, changed, measure) for measure in _tested_measures()]
        texts[PublishedFile.CONDITION_CHANGES] = csv_text(comparisons_table(_joined(conditions)))
        texts[PublishedFile.CONDITION_CHANGES_LATEX] = comparisons_latex(conditions)
    return texts


def _joined(families: Sequence[Sequence[Comparison]]) -> tuple[Comparison, ...]:
    return tuple(item for family in families for item in family)


def _study_texts(
    record: StudyRecord, runs: StudyRuns, summaries: Sequence[CellSummary]
) -> dict[PublishedFile, TableText]:
    averages = overview(summaries)
    texts = {
        PublishedFile.RUNS: csv_text(runs_table(record.outcomes)),
        PublishedFile.SUMMARY: csv_text(summary_table(summaries)),
        PublishedFile.SUMMARY_LATEX: summary_latex(summaries),
        PublishedFile.OVERVIEW: csv_text(overview_table(averages)),
        PublishedFile.OVERVIEW_LATEX: overview_latex(averages),
        **_comparison_texts(runs),
    }
    if record.study in {Study.DETECTION, Study.PREVALENCE}:
        effects = class_comparisons(runs)
        if effects:
            texts[PublishedFile.CLASS_EFFECTS] = csv_text(class_effects_table(effects))
            texts[PublishedFile.CLASS_EFFECTS_LATEX] = class_effects_latex(effects)
    if record.study is Study.ROBUSTNESS:
        report = judge_defense(runs)
        texts[PublishedFile.DEFENSE] = csv_text(defense_table(report))
        texts[PublishedFile.DEFENSE_LATEX] = defense_latex(report)
    if record.study is Study.DETECTION:
        deployments = record.deployments
        texts[PublishedFile.DEPLOYMENT] = csv_text(deployment_table(deployments))
        texts[PublishedFile.DEPLOYMENT_LATEX] = deployment_latex(deployments)
    return texts


def _condition_charts(
    runs: StudyRuns, summaries: Sequence[CellSummary]
) -> Iterator[tuple[FileName, CurveChart | GainChart | None]]:
    for family in method_families(runs):
        condition = family[0].reference.condition
        if attacked_cohort(condition) is not None:
            continue
        found = [item for item in summaries if item.treatment.condition == condition]
        gains = [cell_differences(runs, contrast, Measure.MACRO_F1) for contrast in family]
        yield figure_file(FigureName.GAINS, condition), gains_chart(gains)
        yield figure_file(FigureName.LABELS, condition), labels_chart(found)
        yield (
            figure_file(FigureName.FALSE_POSITIVES, condition),
            false_positives_chart(found, condition),
        )


def _study_charts(
    runs: StudyRuns, summaries: Sequence[CellSummary]
) -> Iterator[tuple[FileName, CurveChart | GainChart | None]]:
    yield from _condition_charts(runs, summaries)
    quiet = [condition for condition in runs.conditions() if attacked_cohort(condition) is None]
    if len(quiet) > 1:
        chart = conditions_chart(
            [item for item in summaries if item.treatment.condition in quiet], quiet
        )
        yield FileName(FigureName.CONDITIONS), chart
    attacked = dict.fromkeys(
        item.cell.dataset
        for item in summaries
        if attacked_cohort(item.treatment.condition) is not None
    )
    for dataset in attacked:
        yield figure_file(FigureName.ATTACKS, dataset), attacks_chart(summaries, dataset)


@stage
def publish_study(record: StudyRecord, figures: FigureOutput = FigureOutput.SOURCE) -> None:
    runs = group_runs(record.outcomes)
    summaries = summarize_cells(runs)
    texts = _study_texts(record, runs, summaries)
    drawings = {
        published_figure(record.study, name): chart_latex(chart)
        for name, chart in _study_charts(runs, summaries)
        if chart is not None
    }
    vectors = render_figures(drawings, figures)
    written = {published_file(record.study, name) for name in texts} | set(drawings) | set(vectors)
    remove_files({published_file(record.study, PublishedFile.PROVENANCE)})
    for name, text in texts.items():
        write_text(published_file(record.study, name), text)
    for path, drawing in drawings.items():
        write_text(path, drawing)
    for path, data in vectors.items():
        write_figure(path, data)
    remove_files(publication_files(record.study) - written)
    if publication_files(record.study) != written:
        raise DataIntegrityError(f"Unexpected publication inventory for {record.study}")
    record_publication(record)


@stage
def publish_results(study: Study | None, figures: FigureOutput = FigureOutput.SOURCE) -> None:
    records = load_studies(tuple(Study) if study is None else (study,))
    check_other_publications(records)
    for record in records:
        publish_study(record, figures)
