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
    assert [item.codes.rank for item in report.datasets] == [9, 8, 11, 11]
    assert [item.codes.smallest_distance for item in report.datasets] == [0, 0, 0, 1]
    assert [sum(map(len, item.codes.collisions)) for item in report.datasets] == [2, 5, 5, 0]
    assert {"Mirai-greeth_flood", "Mirai-greip_flood"} in [
        set(group) for group in report.datasets[1].codes.collisions
    ]
    assert [item.labeled_flows for item in report.datasets] == [200, 260, 300, 220]
    assert report.study_config != report.runtime_config


def test_a_missing_dataset_is_named_and_no_report_is_written() -> None:
    with pytest.raises(DataIntegrityError, match="TON-IoT"):
        check_setup()
    assert not doctor_report_path().exists()
