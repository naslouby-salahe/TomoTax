import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.support.workspace import change_runtime, change_study
from tomotax.config import (
    DatasetSettings,
    DeviceDatasetSettings,
    dataset_settings,
    datasets_config_path,
    project_config,
    project_config_path,
    recording_settings,
    runtime_settings,
    study_config,
)
from tomotax.types import ConfigurationError, Dataset


def test_the_study_describes_every_dataset() -> None:
    assert set(study_config().datasets) == set(Dataset)


def test_each_file_is_read_once() -> None:
    assert study_config() is study_config()
    assert runtime_settings() is runtime_settings()


@pytest.mark.parametrize("path", [project_config_path(), datasets_config_path()])
@pytest.mark.parametrize("text", ["{}\n", "[\n", "unknown: {}\n", "- 1\n", None])
def test_an_invalid_or_missing_file_is_a_configuration_error(path: Path, text: str | None) -> None:
    if text is None:
        path.unlink()
    else:
        path.write_text(text, encoding="utf-8")
    project_config.cache_clear()
    with pytest.raises(ConfigurationError, match=str(path)):
        _ = study_config()


@pytest.mark.parametrize("value", [math.nan, 0, "soon"])
def test_an_impossible_runtime_value_is_rejected(value: float | str) -> None:
    change_runtime("report_every_seconds", value=value)
    with pytest.raises(ConfigurationError, match="report_every_seconds"):
        _ = runtime_settings()


def test_an_unknown_setting_is_rejected() -> None:
    change_runtime("retired_setting", value=1)
    with pytest.raises(ConfigurationError, match="retired_setting"):
        _ = runtime_settings()


@pytest.mark.parametrize("values", [[], [0.5, 0.5], [0.9, 0.1], [-0.1], [1.1]])
def test_operating_thresholds_must_be_ordered_unique_probabilities(values: list[float]) -> None:
    change_study("experiments", "operating_thresholds", value=values)
    with pytest.raises(ConfigurationError, match=r"operating_thresholds|Operating thresholds"):
        _ = study_config()


def test_ranking_curve_grid_needs_multiple_points() -> None:
    change_runtime("presentation", "figures", "ranking_grid_points", value=1)
    with pytest.raises(ConfigurationError, match="ranking_grid_points"):
        _ = runtime_settings()


def test_settings_cannot_be_changed_after_loading() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        runtime_settings().__setattr__("workers", 2)


def test_only_datasets_made_of_recordings_have_recording_settings() -> None:
    assert recording_settings(Dataset.CICIOT).flows_per_recording == 1200
    with pytest.raises(ConfigurationError, match="ton_iot has no settings for recordings"):
        _ = recording_settings(Dataset.TON_IOT)


def test_settings_of_the_wrong_kind_are_refused() -> None:
    assert dataset_settings(Dataset.NBAIOT, DeviceDatasetSettings).recipients
    with pytest.raises(ConfigurationError, match="nbaiot is not described by DatasetSettings"):
        _ = dataset_settings(Dataset.NBAIOT, DatasetSettings)


def test_the_periods_of_a_capture_may_not_overlap() -> None:
    change_study("datasets", "nbaiot", "test_share", value=0.5)
    with pytest.raises(ConfigurationError, match="training_share and test_share overlap"):
        _ = study_config()


def test_a_study_may_only_use_conditions_that_its_dataset_defines() -> None:
    change_study("studies", "prevalence", "conditions", "ton_iot", value=["unheard_of"])
    with pytest.raises(ConfigurationError, match="prevalence uses unknown conditions"):
        _ = study_config()


def test_every_study_must_be_described() -> None:
    change_study("studies", value={})
    with pytest.raises(ConfigurationError, match="studies lacks"):
        _ = study_config()
