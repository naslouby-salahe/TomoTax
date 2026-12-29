import numpy as np

from tomotax.config import runtime_settings, study_config
from tomotax.core.label_maps import (
    CodeStatistics,
    code_statistics,
    count_recoverable_classes,
    recovery_gap,
)
from tomotax.datasets.flows import CategoryCoverage
from tomotax.datasets.sites import SiteDraw, SiteLayout, draw_sites, site_layout
from tomotax.evaluation.metrics import class_f1, count_confusions
from tomotax.experiment.methods import fuse_answers, prepare_fusion
from tomotax.experiment.runs import unit_inputs
from tomotax.experiment.units import WorkUnit
from tomotax.paths import doctor_report_path
from tomotax.runtime.logs import stage, step
from tomotax.runtime.storage import fingerprint, reuse, write_record
from tomotax.types import (
    CachedStage,
    ClassCount,
    ClassName,
    ClassRatios,
    ClassShares,
    ClassVector,
    Condition,
    ConditionName,
    Dataset,
    FileDigest,
    FlowCount,
    FrozenRecord,
    Information,
    ItemCount,
    MeasureVector,
    Method,
    Probabilities,
    Share,
    SiteCount,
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


class ClassInformation(FrozenRecord):
    name: ClassName
    information: Information
    prior_f1: Share
    fused_f1: Share


class InformationReport(FrozenRecord):
    layout: SiteLayout
    classes: tuple[ClassInformation, ...]


class SiteReport(FrozenRecord):
    layout: SiteLayout
    peers: SiteCount
    classes: ClassCount
    codes: CodeStatistics
    coverage: CategoryCoverage
    recoverable_classes: ItemCount
    unshifted_gap: Share
    benign_share: Share


def information_by_class(
    prior: Probabilities, fused: Probabilities, classes: ClassVector
) -> MeasureVector:
    gained = np.sum(fused * np.log(fused / prior), axis=1)
    found = [gained[classes == index].mean() for index in range(len(prior.T))]
    return np.maximum(found, 0)


def _f1_by_class(found: Probabilities, classes: ClassVector) -> MeasureVector:
    predicted = found.argmax(axis=1).astype(np.int64)
    return class_f1(count_confusions(classes, predicted, ClassCount(len(found.T))))


def _compute_information(unit: WorkUnit) -> InformationReport:
    draw = draw_sites(unit.layout)
    task = prepare_fusion(unit, draw)
    prior, fused = task.prior.test, fuse_answers(task, unit.method).test
    classes = draw.test.classes
    information = information_by_class(prior, fused, classes)
    prior_f1, fused_f1 = (_f1_by_class(found, classes) for found in (prior, fused))
    return InformationReport(
        layout=unit.layout,
        classes=tuple(
            ClassInformation(
                name=name,
                information=Information(information.item(index)),
                prior_f1=Share(prior_f1.item(index)),
                fused_f1=Share(fused_f1.item(index)),
            )
            for index, name in enumerate(draw.federation.classes)
        ),
    )


@stage
def measure_information(layout: SiteLayout) -> InformationReport:
    unit = WorkUnit(layout=layout, method=Method.TOMOTAX, attack=None)
    return reuse(
        CachedStage.INFORMATION,
        unit_inputs(unit),
        InformationReport,
        lambda: _compute_information(unit),
    )


def shift_ratios(draw: SiteDraw) -> tuple[ClassRatios, ...]:
    def shares(classes: ClassVector) -> ClassShares:
        return np.bincount(classes, minlength=len(draw.federation.classes)) / len(classes)

    recipient = shares(
        np.concatenate([draw.federation.recipient.classes, draw.hidden.unlabeled_classes])
    )
    return tuple(shares(classes) / recipient for classes in draw.hidden.peer_classes)


@step
def describe_sites(layout: SiteLayout) -> SiteReport:
    draw = draw_sites(layout)
    label_maps, shifts = draw.hidden.label_maps, shift_ratios(draw)
    count = len(draw.federation.classes)
    unshifted = np.ones((len(label_maps), count))
    return SiteReport(
        layout=layout,
        peers=SiteCount(len(draw.federation.peers)),
        classes=ClassCount(count),
        coverage=draw.coverage,
        codes=code_statistics(label_maps, draw.federation.classes),
        recoverable_classes=count_recoverable_classes(label_maps, shifts),
        unshifted_gap=recovery_gap(label_maps, tuple(unshifted), np.full(count, 1 / count)),
        benign_share=Share(np.mean(np.equal(draw.test.classes, draw.federation.benign))),
    )
