from functools import cache

from tomotax.config import runtime_settings
from tomotax.runtime.logs import emit, stage
from tomotax.types import (
    AcceleratorError,
    DeterministicMode,
    DeviceName,
    LogEvent,
    LogField,
    LogLevel,
    TorchDevice,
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
