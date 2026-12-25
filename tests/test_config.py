import pytest

from tests.support.workspace import (
    change_study,
    reload_configuration,
    write_runtime_config,
    write_study_config,
)
from tomotax.config import (
    DatasetSettings,
    DeviceDatasetSettings,
    dataset_settings,
    recording_settings,
    runtime_config_path,
    runtime_settings,
    study_config,
    study_config_path,
)
from tomotax.types import ConfigurationError, Dataset


def test_the_study_describes_every_dataset() -> None:
    assert set(study_config().datasets) == set(Dataset)


def test_each_file_is_read_once() -> None:
    assert study_config() is study_config()
    assert runtime_settings() is runtime_settings()


@pytest.mark.parametrize("text", ["datasets: {}\n", "datasets: [\n", "unknown: 1\n"])
def test_an_invalid_study_file_is_named_in_the_error(text: str) -> None:
    write_study_config(text)
    with pytest.raises(ConfigurationError, match=str(study_config_path())):
        _ = study_config()


def test_an_impossible_runtime_value_is_rejected() -> None:
    write_runtime_config("report_every_seconds: .nan\n")
    with pytest.raises(ConfigurationError, match="report_every_seconds"):
        _ = runtime_settings()


def test_a_missing_file_is_a_configuration_error() -> None:
    runtime_config_path().unlink()
    reload_configuration()
    with pytest.raises(ConfigurationError, match=str(runtime_config_path())):
        _ = runtime_settings()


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
