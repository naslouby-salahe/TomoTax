from typing import Annotated

import typer
from pydantic import TypeAdapter

from tomotax.config import runtime_settings, study_config
from tomotax.datasets.prepare import prepare_dataset
from tomotax.experiment.deployment import measure_deployments
from tomotax.experiment.inspection import check_setup, describe_sites, measure_information
from tomotax.experiment.runs import complete_units
from tomotax.experiment.units import study_layouts, study_units
from tomotax.reporting.records import StudyScope, record_deployments
from tomotax.reporting.results import (
    publish_results,
    write_information_table,
    write_sites_table,
    write_study_tables,
)
from tomotax.runtime.compute import monitored_resources
from tomotax.runtime.logs import configure_logging, prune_run_logs, stage, timed_run
from tomotax.runtime.storage import record_run
from tomotax.types import (
    ConfigurationError,
    Dataset,
    FingerprintMode,
    LabelCount,
    LogVerbosity,
    SeedGroup,
    Study,
    TomoTaxError,
)


def prepare_run(context: typer.Context, verbosity: LogVerbosity = LogVerbosity.INFO) -> None:
    if context.invoked_subcommand == campaign.__name__:
        if runtime_settings().fingerprints is not FingerprintMode.STRICT:
            raise ConfigurationError("A campaign needs strict fingerprints in the configuration")
        if study_config().experiments.seed_group is not SeedGroup.CONFIRMATION:
            raise ConfigurationError("A campaign needs the confirmation seed group")
    configure_logging(verbosity)
    prune_run_logs()
    record_run()
    context.with_resource(monitored_resources())
    context.with_resource(timed_run())


app = typer.Typer(add_completion=False, no_args_is_help=True, callback=prepare_run)


@stage
def doctor() -> None:
    check_setup()


@stage
def data(dataset: Dataset | None = None) -> None:
    for chosen in tuple(Dataset) if dataset is None else (dataset,):
        _ = prepare_dataset(chosen)


@stage
def experiment(
    study: Study,
    dataset: Dataset | None = None,
    labels: Annotated[
        LabelCount | None, typer.Option(parser=TypeAdapter(LabelCount).validate_strings)
    ] = None,
) -> None:
    scope = StudyScope(study=study, dataset=dataset, labels=labels)
    write_study_tables(scope, complete_units(study_units(study, dataset, labels), study))
    match study:
        case Study.DETECTION:
            if scope.is_complete():
                record_deployments(measure_deployments())
        case Study.COMPONENTS:
            layouts = study_layouts(study, dataset, labels)
            write_information_table(study, tuple(map(measure_information, layouts)))
        case Study.LABEL_SHIFT | Study.TAXONOMIES | Study.PREVALENCE:
            layouts = study_layouts(study, dataset, labels)
            write_sites_table(study, tuple(map(describe_sites, layouts)))
        case Study.ROBUSTNESS:
            pass


@stage
def campaign() -> None:
    for study in Study:
        experiment(study)
    publish_results(None)


@stage
def results(study: Study | None = None) -> None:
    publish_results(study)


for _command in (doctor, data, experiment, campaign, results):
    _ = app.command()(_command)


def main() -> None:
    try:
        app()
    except TomoTaxError as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from error
