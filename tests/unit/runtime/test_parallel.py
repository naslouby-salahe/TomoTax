import os
import signal

import pytest

from tests.support.run_log import logged
from tests.support.workspace import change_runtime, change_study
from tomotax.config import project_config_path, study_config
from tomotax.runtime.logs import step, timed_run
from tomotax.runtime.parallel import run_in_processes
from tomotax.types import (
    ConfigurationError,
    LogEvent,
    OperationName,
    ThreadLimit,
    TomoTaxError,
    WorkerLostError,
)

LABEL = OperationName("squares")


@pytest.fixture(autouse=True)
def _two_workers() -> None:
    change_runtime("workers", value=2)


@step
def _square(number: int) -> int:
    return number * number


@step
def _refuse_three(number: int) -> int:
    if number == 3:
        raise TomoTaxError("three is refused")
    return number


def _surroundings(_item: int) -> dict[str, str]:
    return {**{limit: os.environ[limit] for limit in ThreadLimit}, "process": f"{os.getpid()}"}


def _die(number: int) -> int:
    if number == 0:
        os.kill(os.getpid(), signal.SIGKILL)
    return number


def test_results_follow_the_items_and_worker_logs_and_timings_reach_the_parent() -> None:
    with timed_run():
        assert run_in_processes(_square, range(6), LABEL) == (0, 1, 4, 9, 16, 25)
    (timing,) = [
        item for item in logged(LogEvent.TIMING) if item["operation"] == f"{__name__}._square"
    ]
    assert timing["calls"] == 6
    assert logged(LogEvent.PROGRESS)[-1]["done"] == 6


def test_a_failure_in_a_worker_reaches_the_parent_with_its_traceback() -> None:
    with pytest.raises(TomoTaxError, match="three is refused"):
        run_in_processes(_refuse_three, range(5), LABEL)
    (failed,) = logged(LogEvent.OPERATION_FAILED)[:1]
    assert "in _refuse_three" in failed["exception"]


def test_a_killed_worker_ends_the_run() -> None:
    with pytest.raises(WorkerLostError, match="squares"):
        run_in_processes(_die, range(4), LABEL)


def test_workers_limit_their_threads_and_the_parent_environment_is_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ThreadLimit.OPENMP, "7")
    monkeypatch.delenv(ThreadLimit.MKL, raising=False)
    first, _ = run_in_processes(_surroundings, [0, 1], LABEL)
    assert {first[limit] for limit in ThreadLimit} == {"1"}
    assert first["process"] != f"{os.getpid()}"
    assert os.environ[ThreadLimit.OPENMP] == "7"
    assert ThreadLimit.MKL not in os.environ


def test_a_configuration_edited_during_a_run_is_refused() -> None:
    change_study("statistics", "resamples", value=500)
    assert study_config().statistics.resamples == 500
    path = project_config_path()
    text = path.read_text("utf-8")
    path.write_text(text.replace("resamples: 500", "resamples: 600"), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="changed during the run"):
        run_in_processes(_square, [1, 2], LABEL)


def test_one_worker_needs_no_processes() -> None:
    change_runtime("workers", value=1)
    assert run_in_processes(_surroundings_of_this_process, [0, 1], LABEL) == (os.getpid(),) * 2


def _surroundings_of_this_process(_item: int) -> int:
    return os.getpid()
