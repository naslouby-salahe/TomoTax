from collections.abc import Generator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from threading import Event, Thread

import psutil

from tomotax.config import runtime_settings
from tomotax.runtime.logs import emit, step
from tomotax.types import (
    ByteCount,
    FailureDetail,
    Gibibytes,
    LogEvent,
    LogField,
    LogLevel,
    Percent,
    ProcessorDescription,
    ProcessorName,
    ResourceReading,
    TextEncoding,
    Unit,
)


def _gibibytes(amount: ByteCount) -> Gibibytes:
    return Gibibytes(amount / Unit.BYTES_PER_GIBIBYTE)


def _host_reading() -> ResourceReading:
    try:
        process = psutil.Process()
        tree = (process, *process.children(recursive=True))
        resident = ByteCount(sum(member.memory_info().rss for member in tree))
    except psutil.Error as error:
        detail = {LogField.DETAIL: FailureDetail(f"psutil: {error}")}
        emit(LogLevel.DEBUG, LogEvent.RESOURCE_UNREADABLE, detail)
        return {}
    return {
        LogField.CPU_PERCENT: Percent(psutil.cpu_percent()),
        LogField.MEMORY_GIB: _gibibytes(resident),
        LogField.SYSTEM_MEMORY_PERCENT: Percent(psutil.virtual_memory().percent),
    }


@cache
@step
def processor_name() -> ProcessorName:
    listing = Path(ProcessorDescription.LISTING)
    lines = listing.read_text(encoding=TextEncoding.UTF8).splitlines() if listing.is_file() else ()
    for line in lines:
        field, _, name = line.partition(ProcessorDescription.SEPARATOR)
        if field.strip() == ProcessorDescription.MODEL:
            return ProcessorName(name.strip())
    return ProcessorName(ProcessorDescription.UNKNOWN)


def _sample(peaks: ResourceReading) -> None:
    reading = _host_reading()
    emit(LogLevel.DEBUG, LogEvent.RESOURCE_SAMPLE, reading)
    for field, value in reading.items():
        peaks[field] = max(peaks.get(field, value), value)


@contextmanager
def monitored_resources() -> Generator[None]:
    interval = runtime_settings().report_every_seconds
    peaks: ResourceReading = {}
    stopped = Event()

    def watch() -> None:
        while not stopped.wait(interval):
            _sample(peaks)

    _ = psutil.cpu_percent()
    watcher = Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        stopped.set()
        watcher.join()
        _sample(peaks)
        emit(LogLevel.INFO, LogEvent.RESOURCE_SUMMARY, peaks)
