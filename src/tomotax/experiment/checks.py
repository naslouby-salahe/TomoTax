from tomotax.config import runtime_settings, study_config
from tomotax.core.code_statistics import CodeStatistics, code_statistics
from tomotax.datasets.sites import draw_sites, site_layout
from tomotax.paths import doctor_report_path
from tomotax.runtime.logs import stage
from tomotax.runtime.storage import fingerprint, write_record
from tomotax.types import (
    ClassCount,
    Condition,
    ConditionName,
    Dataset,
    FileDigest,
    FlowCount,
    FrozenRecord,
)


class DatasetReport(FrozenRecord):
    dataset: Dataset
    classes: ClassCount
    peer_flows: tuple[FlowCount, ...]
    labeled_flows: FlowCount
    unlabeled_flows: FlowCount
    test_flows: FlowCount
    codes: CodeStatistics


class DoctorReport(FrozenRecord):
    datasets: tuple[DatasetReport, ...]
    study_config: FileDigest
    runtime_config: FileDigest


@stage
def check_dataset(dataset: Dataset) -> DatasetReport:
    experiments = study_config().experiments
    layout = site_layout(
        dataset,
        ConditionName(Condition.STANDARD),
        max(experiments.labels_per_class),
        min(experiments.chosen_seeds()),
    )
    draw = draw_sites(layout)
    recipient = draw.federation.recipient
    return DatasetReport(
        dataset=dataset,
        classes=ClassCount(len(draw.federation.classes)),
        peer_flows=tuple(FlowCount(len(peer.flows)) for peer in draw.federation.peers),
        labeled_flows=FlowCount(len(recipient.labeled)),
        unlabeled_flows=FlowCount(len(recipient.unlabeled)),
        test_flows=FlowCount(len(draw.test.flows)),
        codes=code_statistics(draw.hidden.label_maps, draw.federation.classes),
    )


@stage
def check_setup() -> None:
    report = DoctorReport(
        datasets=tuple(map(check_dataset, Dataset)),
        study_config=fingerprint(study_config()),
        runtime_config=fingerprint(runtime_settings()),
    )
    write_record(doctor_report_path(), report)
