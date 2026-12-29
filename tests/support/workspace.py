from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import cast

import yaml

from tomotax.config import datasets_config_path, project_config, project_config_path

type Settings = dict[str, object]

CONFIGS = Path(__file__).parents[2] / "configs"
STYLE = (CONFIGS / "publication.mplstyle").read_text("utf-8")


def _settings(path: Path) -> Settings:
    return cast("Settings", yaml.safe_load(path.read_text("utf-8")))


PROJECT = _settings(CONFIGS / "project.yaml")
REPOSITORY_STUDY = {
    **cast("Settings", PROJECT["study"]),
    **_settings(CONFIGS / "datasets.yaml"),
}
RUNTIME: Settings = {
    "report_every_seconds": 3600,
    "calls_logged_in_full": 20,
    "kept_run_logs": 100,
    "largest_cache_gib": 1,
    "cpu_threads": 1,
    "blas_threads": 1,
    "workers": 1,
    "worker_memory_gib": 8,
    "device": "cpu",
    "fingerprints": "strict",
    "presentation": cast("Settings", PROJECT["runtime"])["presentation"],
}


def write_config(runtime: Settings, study: Settings) -> None:
    project_config_path().parent.mkdir(exist_ok=True)
    sections = {key: value for key, value in study.items() if key != "datasets"}
    text = yaml.safe_dump({"runtime": runtime, "study": sections}, sort_keys=False)
    project_config_path().write_text(text, encoding="utf-8")
    datasets = yaml.safe_dump({"datasets": study["datasets"]}, sort_keys=False)
    datasets_config_path().write_text(datasets, encoding="utf-8")
    (project_config_path().parent / "publication.mplstyle").write_text(STYLE, encoding="utf-8")
    project_config.cache_clear()


def current_runtime() -> Settings:
    return cast("Settings", _settings(project_config_path())["runtime"])


def current_study() -> Settings:
    study = cast("Settings", _settings(project_config_path())["study"])
    return {**study, **_settings(datasets_config_path())}


def _place(settings: Settings, keys: tuple[str, ...], value: object) -> None:
    for key in keys[:-1]:
        settings = cast("Settings", settings[key])
    settings[keys[-1]] = deepcopy(value)


def change_study_many(updates: Mapping[tuple[str, ...], object]) -> None:
    study = current_study()
    for keys, value in updates.items():
        _place(study, keys, value)
    write_config(current_runtime(), study)


def change_study(*keys: str, value: object) -> None:
    change_study_many({keys: value})


def change_runtime(*keys: str, value: object) -> None:
    runtime = current_runtime()
    _place(runtime, keys, value)
    write_config(runtime, current_study())


def change_presentation(*keys: str, value: object) -> None:
    change_runtime("presentation", *keys, value=value)
