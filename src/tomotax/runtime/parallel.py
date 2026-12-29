import os
import resource
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context

from tomotax.config import runtime_settings, study_config
from tomotax.paths import measurement_source_files
from tomotax.runtime.logs import (
    collected_worker_logs,
    send_logs_to_parent,
    stage,
    timings_sent_to_parent,
    tracked,
)
from tomotax.runtime.storage import code_digest, fingerprint
from tomotax.types import (
    ByteCount,
    ConfigurationError,
    FileDigest,
    ItemCount,
    OperationName,
    ThreadLimit,
    Unit,
    WorkerLostError,
)


@dataclass(frozen=True, slots=True)
class _Origin:
    code: FileDigest
    study: FileDigest
    runtime: FileDigest


@dataclass(frozen=True, slots=True)
class _Task[Item, Result]:
    operation: Callable[[Item], Result]
    argument: Item
    origin: _Origin


def _current_origin() -> _Origin:
    return _Origin(
        code_digest(measurement_source_files()),
        fingerprint(study_config()),
        fingerprint(runtime_settings()),
    )


@contextmanager
def _limited_blas_threads() -> Generator[None]:
    inherited = {name: text for name, text in os.environ.items() if name in set(ThreadLimit)}
    os.environ.update(dict.fromkeys(ThreadLimit, f"{runtime_settings().blas_threads}"))
    try:
        yield
    finally:
        for limit in ThreadLimit:
            _ = os.environ.pop(limit, None)
        os.environ.update(inherited)


def _limit_memory() -> None:
    allowance = ByteCount(round(runtime_settings().worker_memory_gib * Unit.BYTES_PER_GIBIBYTE))
    _, ceiling = resource.getrlimit(resource.RLIMIT_DATA)
    resource.setrlimit(resource.RLIMIT_DATA, (allowance, ceiling))


def _run_task[Item, Result](task: _Task[Item, Result]) -> Result:
    if _current_origin() != task.origin:
        raise ConfigurationError("The code or the configuration changed during the run")
    _limit_memory()
    with timings_sent_to_parent():
        return task.operation(task.argument)


@stage
def run_in_processes[Item, Result](
    operation: Callable[[Item], Result], items: Sequence[Item], label: OperationName
) -> tuple[Result, ...]:
    planned = ItemCount(len(items))
    workers = min(runtime_settings().workers, planned)
    if workers <= 1:
        return tuple(tracked(map(operation, items), planned, label))
    origin = _current_origin()
    context = get_context("spawn")
    with _limited_blas_threads(), collected_worker_logs(context) as outbox:
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=send_logs_to_parent,
            initargs=(outbox,),
        )
        try:
            running = [pool.submit(_run_task, _Task(operation, item, origin)) for item in items]
            for finished in tracked(as_completed(running), planned, label):
                _ = finished.result()
            return tuple(future.result() for future in running)
        except BrokenProcessPool as error:
            raise WorkerLostError(f"A worker process of {label} ended without a result") from error
        finally:
            pool.shutdown(cancel_futures=True)
