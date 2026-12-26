import csv

from tests.support.outcomes import outcome
from tests.support.workspace import change_presentation
from tomotax.paths import runs_table_path, study_record_path, summary_table_path
from tomotax.reporting.records import StudyScope
from tomotax.reporting.tables import (
    csv_text,
    dataset_label,
    measure_label,
    method_label,
    runs_table,
    seed_summary_table,
    write_study_tables,
)
from tomotax.types import Dataset, LabelCount, Measure, Method, Study

OUTCOMES = (outcome(0, 0.4), outcome(1, 0.6), outcome(0, 0.7, labels=10))


def test_the_runs_table_has_one_row_for_each_run() -> None:
    rows = list(csv.DictReader(csv_text(runs_table(OUTCOMES)).splitlines()))
    assert [row["seed"] for row in rows] == ["0", "1", "0"]
    assert float(rows[1]["total_payload_kibibytes"]) == 12.5
    assert float(rows[1]["macro_f1"]) == 0.6
    assert rows[1]["data_digest"] == OUTCOMES[1].sample.data
    assert rows[1]["partition_digest"] == OUTCOMES[1].sample.partition
    assert float(rows[1]["benign_false_positive_rate"]) == 0.1


def test_the_summary_averages_over_seeds_only() -> None:
    rows = {
        row["labels_per_class"]: row
        for row in csv.DictReader(csv_text(seed_summary_table(OUTCOMES)).splitlines())
    }
    assert rows["5"]["seeds"] == "2"
    assert rows["5"]["macro_f1"] == "0.5000 ± 0.1414"
    assert rows["10"]["macro_f1"] == "0.7000"


def test_only_a_complete_study_is_recorded() -> None:
    for labels, is_recorded in ((LabelCount(5), False), (None, True)):
        scope = StudyScope(study=Study.DETECTION, dataset=None, labels=labels)
        write_study_tables(scope, OUTCOMES)
        assert study_record_path(Study.DETECTION).is_file() is is_recorded
    texts = [
        path(Study.DETECTION).read_text("utf-8") for path in (runs_table_path, summary_table_path)
    ]
    assert texts == [csv_text(runs_table(OUTCOMES)), csv_text(seed_summary_table(OUTCOMES))]


def test_names_without_a_label_stay_readable() -> None:
    for names in ("datasets", "measures", "methods"):
        change_presentation(names, value={})
    assert dataset_label(Dataset.TON_IOT) == "ton iot"
    assert measure_label(Measure.MACRO_F1) == "macro f1"
    assert method_label(Method.NO_DEFENSE) == "no defense"


def test_csv_preserves_a_rare_false_alarm_and_unrounded_scores() -> None:
    item = outcome(0, 2 / 3)
    rates = item.detection.model_copy(update={"benign_false_positive_rate": 1 / 3000000})
    raw = csv_text(runs_table([item.model_copy(update={"detection": rates})]))
    (row,) = csv.DictReader(raw.splitlines())
    assert float(row["benign_false_positive_rate"]) == 1 / 3000000
    assert float(row["macro_f1"]) == 2 / 3
