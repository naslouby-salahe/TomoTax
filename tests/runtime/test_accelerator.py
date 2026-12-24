from collections.abc import Iterator

import pytest

from tests.support.run_log import logged
from tests.support.workspace import runtime_text, write_runtime_config
from tomotax.runtime.accelerator import training_device
from tomotax.types import AcceleratorError, LogEvent, TorchDevice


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
    write_runtime_config(runtime_text({"device": "cuda"}))
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(AcceleratorError, match="no CUDA device"):
        training_device()


def test_the_name_of_the_gpu_is_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    write_runtime_config(runtime_text({"device": "cuda"}))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_name", lambda: "Example GPU")
    assert training_device() is TorchDevice.CUDA
    assert "Example GPU" in str(logged(LogEvent.DEVICE_SELECTED)[0])
