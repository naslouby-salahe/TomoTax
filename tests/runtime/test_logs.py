import json
from typing import cast

import pytest
from structlog.testing import capture_logs
from typer.testing import CliRunner

from tests.support.raw_data import write_hosts
from tests.support.workspace import (
    runtime_text,
    write_runtime_config,
)
from tomotax.cli import app
from tomotax.paths import run_log_directory
from tomotax.runtime.logs import (
    configure_logging,
    stage,
    step,
)
from tomotax.types import (
    LogEvent,
    LogField,
    TomoTaxError,
)


@stage
def _double(number: int) -> int:
    return number * 2


@step
def _quiet() -> None:
    return None


@stage
def _explode() -> None:
    raise TomoTaxError("broken")


def _events(captured: object) -> list[dict[str, object]]:
    return cast("list[dict[str, object]]", captured)


def test_stage_logs_start_and_timed_finish_and_returns_the_result() -> None:
    with capture_logs() as captured:
        assert _double(2) == 4
    started, finished = _events(captured)
    assert (started["event"], started["log_level"]) == (LogEvent.OPERATION_STARTED, "debug")
    assert (finished["event"], finished["log_level"]) == (LogEvent.OPERATION_FINISHED, "info")
    assert finished[LogField.OPERATION] == f"{__name__}._double"
    assert cast("float", finished[LogField.SECONDS]) >= 0


def test_step_reports_its_finish_at_debug_level() -> None:
    with capture_logs() as captured:
        _quiet()
    assert _events(captured)[-1]["log_level"] == "debug"


def test_failure_is_logged_with_its_type_and_raised_unchanged() -> None:
    with capture_logs() as captured, pytest.raises(TomoTaxError, match="broken"):
        _explode()
    failed = _events(captured)[-1]
    assert (failed["event"], failed["log_level"]) == (LogEvent.OPERATION_FAILED, "error")
    assert failed[LogField.FAILURE_TYPE] == "TomoTaxError"
    assert failed[LogField.DETAIL] == "broken"


def test_decorated_function_keeps_its_name_and_signature() -> None:
    assert _double.__name__ == "_double"


def test_a_step_called_in_a_big_loop_logs_a_sample_not_every_call() -> None:
    @step
    def tick() -> None:
        return None

    with capture_logs() as captured:
        for _ in range(5000):
            tick()
    finished = [
        entry for entry in _events(captured) if entry["event"] == LogEvent.OPERATION_FINISHED
    ]
    calls = [cast("int", entry[LogField.CALLS]) for entry in finished]
    assert calls[:20] == list(range(1, 21))
    assert calls[-1] == 5000
    assert len(finished) < 60


def test_a_failure_is_logged_however_late_in_the_loop_it_happens() -> None:
    @step
    def check(number: int) -> None:
        if number == 4321:
            raise TomoTaxError("bad record")

    def scan() -> None:
        for number in range(5000):
            check(number)

    with capture_logs() as captured, pytest.raises(TomoTaxError):
        scan()
    failed = _events(captured)[-1]
    assert (failed["event"], failed[LogField.CALLS]) == (LogEvent.OPERATION_FAILED, 4322)
    assert failed["exc_info"]


def test_every_run_keeps_a_full_log_file_while_the_console_stays_quiet(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    _quiet()
    _double(1)
    console = capsys.readouterr().err
    run_log = max(run_log_directory().glob("*.jsonl"))
    kept = run_log.read_text(encoding="utf-8")
    assert "_quiet" in kept
    assert "_double" in kept
    assert "_quiet" not in console
    assert "_double" in console


def test_the_number_of_calls_logged_in_full_comes_from_configuration() -> None:
    @step
    def tick() -> None:
        return None

    write_runtime_config(runtime_text({"calls_logged_in_full": 2}))
    with capture_logs() as captured:
        for _ in range(9):
            tick()
    finished = [
        entry for entry in _events(captured) if entry["event"] == LogEvent.OPERATION_FINISHED
    ]
    assert len(finished) == 2


def test_only_the_newest_run_logs_are_kept() -> None:
    write_hosts(4)
    write_runtime_config(runtime_text({"kept_run_logs": 3}))
    run_log_directory().mkdir(parents=True, exist_ok=True)
    for day in range(1, 6):
        _ = (run_log_directory() / f"2000010{day}T000000000000Z.jsonl").write_text("")
    _ = (run_log_directory() / "notes.txt").write_text("kept")
    assert CliRunner().invoke(app, ["prepare", "--dataset", "ton_iot"]).exit_code == 0
    names = sorted(path.name for path in run_log_directory().iterdir())
    stale = [name for name in names if name.startswith("2000010")]
    assert stale == ["20000105T000000000000Z.jsonl"]
    assert len([name for name in names if name.endswith(".jsonl")]) == 3
    assert "notes.txt" in names


def _printed(output: str, event: LogEvent) -> list[dict[str, str]]:
    lines = [line for line in output.splitlines() if line.startswith("{")]
    records: list[dict[str, str]] = [json.loads(line) for line in lines]
    return [record for record in records if record["event"] == event]


def test_every_run_ends_with_the_time_spent_in_each_operation() -> None:
    write_hosts(4)
    result = CliRunner().invoke(app, ["prepare", "--dataset", "ton_iot"])
    timings = {entry["operation"]: entry for entry in _printed(result.output, LogEvent.TIMING)}
    assert timings["tomotax.cli.prepare"]["calls"] == 1
    seconds = [float(entry["seconds"]) for entry in _printed(result.output, LogEvent.TIMING)]
    assert seconds == sorted(seconds, reverse=True)
    (finished,) = _printed(result.output, LogEvent.RUN_FINISHED)
    assert float(finished["seconds"]) > 0


def test_a_failed_run_is_timed_too() -> None:
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code != 0
    assert _printed(result.output, LogEvent.TIMING)
    assert _printed(result.output, LogEvent.RUN_FINISHED)
