from tests.support.outcomes import outcome
from tomotax.paths import (
    information_table_path,
    runs_table_path,
    sites_table_path,
    study_record_path,
    summary_table_path,
)
from tomotax.reporting.records import StudyScope
from tomotax.reporting.results import (
    write_information_table,
    write_sites_table,
    write_study_tables,
)
from tomotax.reporting.tables import csv_text, runs_table, seed_summary_table
from tomotax.types import LabelCount, Study

OUTCOMES = (outcome(0, 0.4), outcome(1, 0.6), outcome(0, 0.7, labels=10))


def test_only_a_complete_study_is_recorded() -> None:
    for labels, is_recorded in ((LabelCount(5), False), (None, True)):
        scope = StudyScope(study=Study.DETECTION, dataset=None, labels=labels)
        write_study_tables(scope, OUTCOMES)
        assert study_record_path(Study.DETECTION).is_file() is is_recorded
    texts = [
        path(Study.DETECTION).read_text("utf-8") for path in (runs_table_path, summary_table_path)
    ]
    assert texts == [csv_text(runs_table(OUTCOMES)), csv_text(seed_summary_table(OUTCOMES))]


def test_descriptions_of_a_study_are_written_beside_its_runs() -> None:
    write_information_table(Study.COMPONENTS, ())
    write_sites_table(Study.TAXONOMIES, ())
    assert information_table_path(Study.COMPONENTS).is_file()
    assert sites_table_path(Study.TAXONOMIES).is_file()
