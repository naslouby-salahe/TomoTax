from tomotax.config import runtime_settings, study_config
from tomotax.paths import doctor_report_path, raw_source
from tomotax.runtime.logs import stage
from tomotax.runtime.storage import fingerprint, write_record
from tomotax.types import DataIntegrityError, Dataset, FileDigest, FrozenRecord


class DoctorReport(FrozenRecord):
    datasets: tuple[Dataset, ...]
    study_config: FileDigest
    runtime_config: FileDigest


@stage
def check_setup() -> None:
    missing = [f"{raw_source(item)}" for item in Dataset if not raw_source(item).exists()]
    if missing:
        raise DataIntegrityError(f"Raw data are missing: {missing}")
    report = DoctorReport(
        datasets=tuple(Dataset),
        study_config=fingerprint(study_config()),
        runtime_config=fingerprint(runtime_settings()),
    )
    write_record(doctor_report_path(), report)
