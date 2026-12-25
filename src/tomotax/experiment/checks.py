from tomotax.config import runtime_settings, study_config
from tomotax.core.code_statistics import CodeStatistics, code_statistics
from tomotax.datasets.sites import SiteLayout, draw_sites
from tomotax.datasets.taxonomies import usual_peers
from tomotax.paths import doctor_report_path
from tomotax.runtime.logs import stage
from tomotax.runtime.storage import fingerprint, write_record
from tomotax.types import ClassCount, Dataset, FileDigest, FlowCount, FrozenRecord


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
    layout = SiteLayout(
        dataset=dataset,
        labels=max(experiments.labels_per_class),
        seed=min(experiments.development_seeds),
        peers=usual_peers(dataset),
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
        codes=code_statistics(draw.hidden.label_maps),
    )


@stage
def check_setup() -> None:
    report = DoctorReport(
        datasets=tuple(map(check_dataset, Dataset)),
        study_config=fingerprint(study_config()),
        runtime_config=fingerprint(runtime_settings()),
    )
    write_record(doctor_report_path(), report)
