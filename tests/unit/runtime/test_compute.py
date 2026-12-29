from collections.abc import Callable, Iterator
from pathlib import Path

import psutil
import pytest

from tests.support.run_log import logged
from tests.support.workspace import change_runtime
from tomotax.runtime import compute
from tomotax.runtime.compute import (
    monitored_resources,
    processor_name,
    random_generator,
    training_device,
)
from tomotax.types import (
    AcceleratorError,
    LogEvent,
    ProcessorDescription,
    RandomStream,
    Seed,
    TorchDevice,
)


@pytest.fixture(autouse=True)
def forget_the_device() -> Iterator[None]:
    training_device.cache_clear()
    yield
    training_device.cache_clear()


def test_the_configured_device_is_used_and_logged_once() -> None:
    assert training_device() is TorchDevice.CPU
    assert training_device() is TorchDevice.CPU
    import torch

    assert torch.are_deterministic_algorithms_enabled()
    assert torch.get_num_threads() == 1
    assert len(logged(LogEvent.DEVICE_SELECTED)) == 1


def test_a_missing_gpu_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    change_runtime("device", value="cuda")
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(AcceleratorError, match="no CUDA device"):
        training_device()


def test_the_name_of_the_gpu_is_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    change_runtime("device", value="cuda")
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_name", lambda: "Example GPU")
    assert training_device() is TorchDevice.CUDA
    assert "Example GPU" in str(logged(LogEvent.DEVICE_SELECTED)[0])


def _draw(seed: int, stream: RandomStream) -> bytes:
    return random_generator(Seed(seed), stream).random(4).tobytes()


def test_a_seed_repeats_its_draws_and_streams_differ() -> None:
    first = _draw(1, RandomStream.ROLES)
    assert first == _draw(1, RandomStream.ROLES)
    assert first != _draw(2, RandomStream.ROLES)
    assert first != _draw(1, RandomStream.PEER_FLOWS)


def test_a_run_ends_with_its_highest_resource_readings() -> None:
    change_runtime("report_every_seconds", value=0.01)
    with monitored_resources():
        while len(logged(LogEvent.RESOURCE_SAMPLE)) < 2:
            pass
    (summary,) = logged(LogEvent.RESOURCE_SUMMARY)
    samples = [item["memory_gib"] for item in logged(LogEvent.RESOURCE_SAMPLE)]
    assert summary["memory_gib"] == max(samples)
    assert float(summary["memory_gib"]) > 0


def test_unreadable_counters_are_logged_and_do_not_stop_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_process() -> psutil.Process:
        raise psutil.AccessDenied(1)

    monkeypatch.setattr(psutil, "Process", no_process)
    with monitored_resources():
        pass
    details = [item["detail"] for item in logged(LogEvent.RESOURCE_UNREADABLE)]
    assert [detail.partition(":")[0] for detail in details] == ["psutil"]


def _listing(path: Path) -> Callable[[ProcessorDescription], Path]:
    def opened(_: ProcessorDescription) -> Path:
        return path

    return opened


def test_the_processor_is_named_or_marked_as_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    listing = tmp_path / "processors"
    monkeypatch.setattr(compute, "Path", _listing(listing))
    texts = {"model name : Small Chip 9\n": "Small Chip 9", "": ProcessorDescription.UNKNOWN}
    for text, name in texts.items():
        listing.write_text(text, encoding="utf-8")
        processor_name.cache_clear()
        assert processor_name() == name
    processor_name.cache_clear()
