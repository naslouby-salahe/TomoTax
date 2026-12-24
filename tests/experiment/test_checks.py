import pytest

from tomotax.experiment.checks import DoctorReport, check_setup
from tomotax.paths import doctor_report_path, raw_source
from tomotax.types import DataIntegrityError, Dataset


def test_the_report_names_every_dataset_and_both_config_files() -> None:
    check_setup()
    report = DoctorReport.model_validate_json(doctor_report_path().read_bytes())
    assert report.datasets == tuple(Dataset)
    assert report.study_config != report.runtime_config


def test_a_missing_dataset_is_named_and_no_report_is_written() -> None:
    raw_source(Dataset.TON_IOT).rmdir()
    with pytest.raises(DataIntegrityError, match="TON-IoT"):
        check_setup()
    assert not doctor_report_path().exists()
