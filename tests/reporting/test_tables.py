import csv

from tests.support.outcomes import outcome
from tomotax.paths import runs_table_path, summary_table_path
from tomotax.reporting.tables import runs_table, summary_table, write_study_tables
from tomotax.types import Study

OUTCOMES = (outcome(0, 0.4), outcome(1, 0.6), outcome(0, 0.7, labels=10))


def test_the_runs_table_has_one_row_for_each_run() -> None:
    rows = list(csv.DictReader(runs_table(OUTCOMES).splitlines()))
    assert [row["seed"] for row in rows] == ["0", "1", "0"]
    assert rows[1]["macro_f1"] == "0.600000"
    assert rows[1]["benign_false_positive_rate"] == "0.100000"


def test_the_summary_averages_over_seeds_only() -> None:
    rows = {
        row["labels_per_class"]: row for row in csv.DictReader(summary_table(OUTCOMES).splitlines())
    }
    assert rows["5"]["seeds"] == "2"
    assert rows["5"]["macro_f1"] == "0.5000 ± 0.1000"
    assert rows["10"]["macro_f1"] == "0.7000 ± 0.0000"


def test_both_tables_are_written() -> None:
    write_study_tables(Study.DETECTION, OUTCOMES)
    assert runs_table_path(Study.DETECTION).read_text("utf-8") == runs_table(OUTCOMES)
    assert summary_table_path(Study.DETECTION).read_text("utf-8") == summary_table(OUTCOMES)
