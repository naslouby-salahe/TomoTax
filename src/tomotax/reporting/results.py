from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from tomotax.evaluation.metrics import RunOutcome, attacked_cohort
from tomotax.evaluation.statistics import (
    CellSummary,
    Contrast,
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
from tomotax.experiment.inspection import InformationReport, SiteReport
from tomotax.paths import (
    figure_file,
    information_table_path,
    published_file,
    published_folder,
    runs_table_path,
    sites_table_path,
    summary_table_path,
)
from tomotax.reporting.figures import (
    CurveChart,
    GainChart,
    attacks_chart,
    conditions_chart,
    false_positives_chart,
    gains_chart,
    labels_chart,
    render_chart,
)
from tomotax.reporting.records import (
    PublishedProvenance,
    StudyRecord,
    StudyScope,
    load_studies,
    record_study,
)
from tomotax.reporting.tables import (
    cell_differences_table,
    class_effects_latex,
    class_effects_table,
    comparisons_latex,
    comparisons_table,
    csv_text,
    defense_latex,
    defense_table,
    deployment_latex,
    deployment_table,
    information_table,
    overview_latex,
    overview_table,
    runs_table,
    seed_summary_table,
    sites_table,
    summary_latex,
    summary_table,
)
from tomotax.runtime.logs import stage
from tomotax.runtime.storage import (
    clear_directory,
    current_provenance,
    write_figure,
    write_record,
    write_text,
)
from tomotax.types import (
    FigureBytes,
    FigureName,
    FileName,
    Measure,
    PublishedFile,
    Study,
    TableText,
)


@dataclass(frozen=True, slots=True)
class NamedChart:
    name: FileName
    chart: CurveChart | GainChart | None


@dataclass(frozen=True, slots=True)
class Publication:
    record: StudyRecord
    texts: Mapping[PublishedFile, TableText]
    figures: Mapping[FileName, FigureBytes]


@stage
def write_study_tables(scope: StudyScope, outcomes: Sequence[RunOutcome]) -> None:
    write_text(runs_table_path(scope.study), csv_text(runs_table(outcomes)))
    write_text(summary_table_path(scope.study), csv_text(seed_summary_table(outcomes)))
    record_study(scope, outcomes)


@stage
def write_information_table(study: Study, reports: Sequence[InformationReport]) -> None:
    write_text(information_table_path(study), csv_text(information_table(reports)))


@stage
def write_sites_table(study: Study, reports: Sequence[SiteReport]) -> None:
    write_text(sites_table_path(study), csv_text(sites_table(reports)))


def _tested_families(
    runs: StudyRuns,
    families: Sequence[Sequence[Contrast]],
    table: PublishedFile,
    latex: PublishedFile,
) -> dict[PublishedFile, TableText]:
    compared = [
        compare_family(runs, family, measure)
        for family in families
        for measure in Measure
        if family and measure is not Measure.EXCHANGED_KIBIBYTES
    ]
    if not compared:
        return {}
    rows = [comparison for comparisons in compared for comparison in comparisons]
    return {
        table: csv_text(comparisons_table(rows)),
        latex: comparisons_latex(compared),
    }


def _comparison_texts(runs: StudyRuns) -> dict[PublishedFile, TableText]:
    families = method_families(runs)
    contrasts = [contrast for family in families for contrast in family]
    differences = [
        item
        for contrast in contrasts
        for measure in Measure
        for item in cell_differences(runs, contrast, measure)
    ]
    return {
        PublishedFile.CELL_DIFFERENCES: csv_text(cell_differences_table(differences)),
        **_tested_families(
            runs, families, PublishedFile.COMPARISONS, PublishedFile.COMPARISONS_LATEX
        ),
        **_tested_families(
            runs,
            [condition_family(runs)],
            PublishedFile.CONDITION_CHANGES,
            PublishedFile.CONDITION_CHANGES_LATEX,
        ),
    }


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
    effects = ()
    if record.study in {Study.DETECTION, Study.PREVALENCE}:
        effects = class_comparisons(runs)
    if effects:
        texts[PublishedFile.CLASS_EFFECTS] = csv_text(class_effects_table(effects))
        texts[PublishedFile.CLASS_EFFECTS_LATEX] = class_effects_latex(effects)
    if record.study is Study.ROBUSTNESS:
        report = judge_defense(runs)
        texts[PublishedFile.DEFENSE] = csv_text(defense_table(report))
        texts[PublishedFile.DEFENSE_LATEX] = defense_latex(report)
    if record.deployments:
        texts[PublishedFile.DEPLOYMENT] = csv_text(deployment_table(record.deployments))
        texts[PublishedFile.DEPLOYMENT_LATEX] = deployment_latex(record.deployments)
    return texts


def _method_charts(
    runs: StudyRuns, summaries: Sequence[CellSummary], family: Sequence[Contrast]
) -> Iterator[NamedChart]:
    condition = family[0].reference.condition
    found = [item for item in summaries if item.treatment.condition == condition]
    gains = [cell_differences(runs, contrast, Measure.MACRO_F1) for contrast in family]
    yield NamedChart(figure_file(FigureName.GAINS, condition), gains_chart(gains))
    yield NamedChart(figure_file(FigureName.LABELS, condition), labels_chart(found))
    yield NamedChart(
        figure_file(FigureName.FALSE_POSITIVES, condition),
        false_positives_chart(found, condition),
    )


def _study_charts(runs: StudyRuns, summaries: Sequence[CellSummary]) -> Iterator[NamedChart]:
    quiet = [condition for condition in runs.conditions() if attacked_cohort(condition) is None]
    for family in method_families(runs):
        if family[0].reference.condition in quiet:
            yield from _method_charts(runs, summaries, family)
    if len(quiet) > 1:
        calm = [item for item in summaries if item.treatment.condition in quiet]
        yield NamedChart(FileName(FigureName.CONDITIONS), conditions_chart(calm, quiet))
    attacked = [item for item in summaries if item.treatment.condition not in quiet]
    for dataset in dict.fromkeys(item.cell.dataset for item in attacked):
        chart = attacks_chart(summaries, dataset)
        yield NamedChart(figure_file(FigureName.ATTACKS, dataset), chart)


def _publication(record: StudyRecord) -> Publication:
    runs = group_runs(record.outcomes)
    summaries = summarize_cells(runs)
    return Publication(
        record=record,
        texts=_study_texts(record, runs, summaries),
        figures={
            FileName(f"{named.name}.{extension}"): data
            for named in _study_charts(runs, summaries)
            if named.chart is not None
            for extension, data in render_chart(named.chart).items()
        },
    )


@stage
def _write_publication(publication: Publication) -> None:
    record = publication.record
    clear_directory(published_folder(record.study))
    for name, text in publication.texts.items():
        write_text(published_file(record.study, name), text)
    for name, data in publication.figures.items():
        write_figure(published_file(record.study, name), data)
    provenance = PublishedProvenance(
        study=record.study,
        measured=record.provenance,
        published=current_provenance(),
        splits=record.splits,
    )
    write_record(published_file(record.study, PublishedFile.PROVENANCE), provenance)


@stage
def publish_results(study: Study | None) -> None:
    records = load_studies(tuple(Study) if study is None else (study,))
    for publication in tuple(map(_publication, records)):
        _write_publication(publication)
