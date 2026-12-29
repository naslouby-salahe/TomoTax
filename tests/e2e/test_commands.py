import pytest
from typer.testing import CliRunner

from tests.support.federations import shorten_study
from tests.support.outcomes import small_study
from tests.support.raw_data import write_every_dataset, write_hosts
from tests.support.records import reporting_plan, some_deployments
from tests.support.workspace import change_study
from tomotax import cli
from tomotax.cli import app
from tomotax.evaluation.metrics import RunOutcome
from tomotax.experiment.inspection import DoctorReport
from tomotax.paths import (
    doctor_report_path,
    information_table_path,
    prepared_manifest_path,
    published_file,
    published_folder,
    runs_table_path,
    sites_table_path,
)
from tomotax.types import (
    Attack,
    Dataset,
    LogEvent,
    PublishedFile,
    Study,
)

DEBUG_LINE = '"level": "debug"'


def test_doctor_checks_every_dataset_and_writes_its_report() -> None:
    write_every_dataset()
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert LogEvent.RESOURCE_SUMMARY in result.output
    assert LogEvent.TIMING in result.output
    report = DoctorReport.model_validate_json(doctor_report_path().read_bytes())
    assert [item.dataset for item in report.datasets] == list(Dataset)


def test_debug_steps_reach_the_console_only_when_asked_for() -> None:
    write_every_dataset()
    assert DEBUG_LINE not in CliRunner().invoke(app, ["doctor"]).output
    assert DEBUG_LINE in CliRunner().invoke(app, ["--verbosity", "debug", "doctor"]).output


@pytest.mark.parametrize("arguments", [["data"], ["data", "--dataset", "ton_iot"]])
def test_data_stores_the_chosen_datasets(arguments: list[str]) -> None:
    write_every_dataset()
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    assert prepared_manifest_path(Dataset.TON_IOT).is_file()


def test_detection_writes_its_tables() -> None:
    write_hosts(60)
    shorten_study()
    result = CliRunner().invoke(
        app, ["experiment", "detection", "--dataset", "ton_iot", "--labels", "5"]
    )
    assert result.exit_code == 0, result.output
    assert runs_table_path(Study.DETECTION).is_file()


def test_a_complete_study_can_be_published(monkeypatch: pytest.MonkeyPatch) -> None:
    reporting_plan()

    def finished(*_: object) -> tuple[RunOutcome, ...]:
        return tuple(small_study())

    monkeypatch.setattr(cli, "complete_units", finished)
    monkeypatch.setattr(cli, "measure_deployments", some_deployments)
    for arguments in (["experiment", "detection"], ["results", "--study", "detection"]):
        result = CliRunner().invoke(app, arguments)
        assert result.exit_code == 0, result.output
    assert published_file(published_folder(Study.DETECTION), PublishedFile.DEPLOYMENT).is_file()


def test_a_label_count_must_be_a_whole_number() -> None:
    assert CliRunner().invoke(app, ["experiment", "detection", "--labels", "few"]).exit_code == 2


@pytest.mark.parametrize("method", ["stacking", "no_defense"])
def test_robustness_measures_every_attack(method: str) -> None:
    write_hosts(60)
    shorten_study()
    change_study("experiments", "seeds", "development", value=[0])
    change_study("robustness", "labels_per_class", value=[5])
    change_study("probe", "most_folds", value=2)
    change_study("robustness", "methods", value=[method])
    change_study("robustness", "cohorts", value={"ton_iot": [{"peers": 4, "dishonest": [2]}]})
    result = CliRunner().invoke(app, ["experiment", "robustness", "--dataset", "ton_iot"])
    assert result.exit_code == 0, result.output
    table = runs_table_path(Study.ROBUSTNESS).read_text("utf-8")
    assert table.count("2 of 4 peers") == len(Attack)


@pytest.mark.parametrize(
    "study", [Study.COMPONENTS, Study.LABEL_SHIFT, Study.TAXONOMIES, Study.PREVALENCE]
)
def test_a_study_writes_its_tables_and_its_description(study: Study) -> None:
    write_hosts(400)
    shorten_study()
    change_study("datasets", "ton_iot", "most_flows_per_class", value=60)
    change_study("sites", "fewest_attack_flows", value=1)
    change_study("sites", "fewest_peer_flows", value=5)
    change_study("experiments", "seeds", "development", value=[0])
    change_study("studies", study, "methods", value=["tomotax"])
    arguments = ["experiment", study, "--dataset", "ton_iot", "--labels", "10"]
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    assert runs_table_path(study).is_file()
    described = information_table_path if study is Study.COMPONENTS else sites_table_path
    assert described(study).is_file()
