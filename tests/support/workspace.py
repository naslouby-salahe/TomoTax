from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import cast

import yaml

from tomotax.config import (
    runtime_config_path,
    runtime_settings,
    study_config,
    study_config_path,
)

CONFIGS = Path(__file__).parents[2] / "configs"
REPOSITORY_STUDY = (CONFIGS / "study.yaml").read_text("utf-8")
REPOSITORY_STUDY_DATA = cast("dict[str, object]", yaml.safe_load(REPOSITORY_STUDY))
REPOSITORY_RUNTIME = cast(
    "dict[str, object]", yaml.safe_load((CONFIGS / "runtime.yaml").read_text("utf-8"))
)


def runtime_text(changes: Mapping[str, float | str] | None = None) -> str:
    settings = {
        "report_every_seconds": 3600,
        "calls_logged_in_full": 20,
        "kept_run_logs": 100,
        "largest_cache_gib": 1,
        "cpu_threads": 1,
        "blas_threads": 1,
        "workers": 1,
        "worker_memory_gib": 8,
        "device": "cpu",
        "presentation": REPOSITORY_RUNTIME["presentation"],
    }
    return yaml.safe_dump({**settings, **(changes or {})}, sort_keys=False)


RUNTIME = runtime_text()


def reload_configuration() -> None:
    runtime_settings.cache_clear()
    study_config.cache_clear()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    reload_configuration()


def write_runtime_config(text: str = RUNTIME) -> None:
    _write(runtime_config_path(), text)


def write_study_config(text: str = REPOSITORY_STUDY) -> None:
    _write(study_config_path(), text)


def change_study_many(updates: Mapping[tuple[str, ...], object]) -> None:
    study = cast("dict[str, object]", yaml.safe_load(study_config_path().read_text("utf-8")))
    for keys, value in updates.items():
        section = study
        for key in keys[:-1]:
            section = cast("dict[str, object]", section[key])
        section[keys[-1]] = deepcopy(value)
    write_study_config(yaml.safe_dump(study, sort_keys=False))


def change_study(*keys: str, value: object) -> None:
    change_study_many({keys: value})


def change_presentation(*keys: str, value: object) -> None:
    runtime = cast("dict[str, object]", yaml.safe_load(runtime_config_path().read_text("utf-8")))
    section = cast("dict[str, object]", runtime["presentation"])
    for key in keys[:-1]:
        section = cast("dict[str, object]", section[key])
    section[keys[-1]] = value
    write_runtime_config(yaml.safe_dump(runtime, sort_keys=False))
