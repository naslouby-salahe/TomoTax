import hashlib
from collections.abc import Generator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from threading import Event, Thread

import numpy as np
import psutil

from tomotax.config import runtime_settings
from tomotax.runtime.logs import emit, stage, step
from tomotax.types import (
    AcceleratorError,
    ByteCount,
    DeterministicMode,
    DeviceName,
    FailureDetail,
    Gibibytes,
    LogEvent,
    LogField,
    LogLevel,
    Percent,
    ProcessorDescription,
    ProcessorName,
    RandomStream,
    ResourceReading,
    Seed,
    TextEncoding,
    TorchDevice,
    Unit,
)


@cache
@stage
def training_device() -> TorchDevice:
    import torch

    torch.set_num_threads(runtime_settings().cpu_threads)
    torch.set_deterministic_debug_mode(DeterministicMode.ERROR)
    device = runtime_settings().device
    name = DeviceName(device)
    if device is TorchDevice.CUDA:
        if not torch.cuda.is_available():
            raise AcceleratorError("The configuration asks for CUDA, but no CUDA device is visible")
        name = DeviceName(f"{torch.cuda.get_device_name()} (CUDA {torch.version.cuda})")
    emit(LogLevel.INFO, LogEvent.DEVICE_SELECTED, {LogField.DEVICE: name})
    return device


def seed_training(seed: Seed) -> None:
    import torch

    _ = torch.default_generator.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def random_generator(seed: Seed, stream: RandomStream) -> np.random.Generator:
    digest = hashlib.sha256(stream.encode(TextEncoding.UTF8)).digest()
    return np.random.default_rng([seed, *digest])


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
