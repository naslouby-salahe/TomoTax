import typer

from tomotax.config import runtime_settings, study_config
from tomotax.experiment.checks import check_setup
from tomotax.runtime.logs import configure_logging, prune_run_logs, stage, timed_run
from tomotax.runtime.provenance import record_run
from tomotax.runtime.resources import monitored_resources
from tomotax.types import LogVerbosity, TomoTaxError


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


for _command in (doctor,):
    app.command()(_command)


def main() -> None:
    try:
        app()
    except TomoTaxError as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from error
