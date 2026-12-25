import os
from argparse import Namespace
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, cast

import pytest
import structlog
from threadpoolctl import threadpool_limits

from tests.support.workspace import write_runtime_config, write_study_config
from tomotax.runtime.logs import close_logging, configure_logging

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _ = os.environ.setdefault(_variable, "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
_ = threadpool_limits(1)

TRAINING_FOLDERS = {"baselines", "experiment", "federation", "learning"}
ARCHITECTURE_ROOT = Path(__file__).resolve().parent / "architecture"


@pytest.fixture(autouse=True)
def isolated_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    write_runtime_config()
    write_study_config()
    configure_logging()
    yield
    close_logging()
    structlog.reset_defaults()


class _CoveragePlugin(Protocol):
    options: Namespace


def architecture_only(paths: list[Path]) -> bool:
    if not paths:
        return False
    return all(path == ARCHITECTURE_ROOT or ARCHITECTURE_ROOT in path.parents for path in paths)


def load_training_libraries() -> None:
    import lightgbm
    import sklearn.linear_model
    import torch

    parameter = torch.nn.Parameter(torch.zeros(1))
    torch.optim.AdamW([parameter]).zero_grad()
    assert lightgbm.Dataset is not None
    assert sklearn.linear_model.LogisticRegression is not None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    collected = [Path(str(item.path)).resolve() for item in items]
    trains = any(TRAINING_FOLDERS & set(path.parts) for path in collected)
    if trains and not config.getoption("--collect-only", default=False):
        load_training_libraries()
    if not architecture_only(collected):
        return
    config.option.cov_fail_under = 0
    coverage = cast("_CoveragePlugin | None", config.pluginmanager.get_plugin("_cov"))
    if coverage is not None:
        coverage.options.cov_fail_under = 0
