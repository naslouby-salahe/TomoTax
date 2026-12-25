from typing import Annotated

import typer
from pydantic import TypeAdapter

from tomotax.config import runtime_settings, study_config
from tomotax.datasets.prepare import prepare_dataset
from tomotax.experiment.checks import check_setup
from tomotax.experiment.deployment import measure_deployments
from tomotax.experiment.studies import run_detection, run_robustness
from tomotax.reporting.records import StudyScope, record_deployments
from tomotax.reporting.results import publish_results
from tomotax.reporting.tables import write_study_tables
from tomotax.runtime.logs import configure_logging, prune_run_logs, stage, timed_run
from tomotax.runtime.provenance import record_run
from tomotax.runtime.resources import monitored_resources
from tomotax.types import Dataset, LabelCount, LogVerbosity, Study, TomoTaxError


@stage
def read_configuration() -> None:
    _ = runtime_settings()
    _ = study_config()


def prepare_run(context: typer.Context, verbosity: LogVerbosity = LogVerbosity.INFO) -> None:
    configure_logging(verbosity)
    read_configuration()
    prune_run_logs()
    record_run()
    context.with_resource(monitored_resources())
    context.with_resource(timed_run())


app = typer.Typer(add_completion=False, no_args_is_help=True, callback=prepare_run)


@stage
def doctor() -> None:
    check_setup()


@stage
def prepare(dataset: Dataset | None = None) -> None:
    for chosen in tuple(Dataset) if dataset is None else (dataset,):
        _ = prepare_dataset(chosen)


@stage
def detection(
    dataset: Dataset | None = None,
    labels: Annotated[
        LabelCount | None, typer.Option(parser=TypeAdapter(LabelCount).validate_strings)
    ] = None,
) -> None:
    scope = StudyScope(study=Study.DETECTION, dataset=dataset, labels=labels)
    write_study_tables(scope, run_detection(dataset, labels))
    if scope.is_complete():
        record_deployments(measure_deployments())


@stage
def robustness(dataset: Dataset | None = None) -> None:
    write_study_tables(
        StudyScope(study=Study.ROBUSTNESS, dataset=dataset, labels=None), run_robustness(dataset)
    )


@stage
def results(study: Study | None = None) -> None:
    publish_results(study)


for _command in (doctor, prepare, detection, robustness, results):
    app.command()(_command)


def main() -> None:
    try:
        app()
    except TomoTaxError as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from error
