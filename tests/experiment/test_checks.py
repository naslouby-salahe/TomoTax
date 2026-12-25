import pytest

from tests.support.raw_data import write_every_dataset
from tomotax.experiment.checks import DoctorReport, check_setup
from tomotax.paths import doctor_report_path
from tomotax.types import DataIntegrityError, Dataset


def test_the_report_describes_every_dataset_and_both_config_files() -> None:
    write_every_dataset()
    check_setup()
    report = DoctorReport.model_validate_json(doctor_report_path().read_bytes())
    assert [item.dataset for item in report.datasets] == list(Dataset)
    assert report.datasets[0].codes.rank == 9
    assert report.datasets[0].labeled_flows == 200
    assert report.datasets[1].codes.rank == 8
    assert report.datasets[1].codes.smallest_distance == 0
    assert report.study_config != report.runtime_config


def test_a_missing_dataset_is_named_and_no_report_is_written() -> None:
    with pytest.raises(DataIntegrityError, match="TON-IoT"):
        check_setup()
    assert not doctor_report_path().exists()
