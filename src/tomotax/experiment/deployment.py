import time

import numpy as np

from tomotax.config import study_config
from tomotax.datasets.sites import draw_sites, site_layout
from tomotax.evaluation.metrics import ClassSupport
from tomotax.experiment.peer_methods import fuse_answers, prepare_fusion
from tomotax.experiment.runs import UnitInputs, unit_inputs
from tomotax.experiment.units import WorkUnit
from tomotax.learning.student import distill
from tomotax.learning.trees import TreeModel
from tomotax.runtime.logs import stage, step
from tomotax.runtime.resources import processor_name
from tomotax.runtime.reuse import reuse
from tomotax.types import (
    CachedStage,
    Condition,
    ConditionName,
    DataIntegrityError,
    Dataset,
    FlowCount,
    FlowMatrix,
    FrozenRecord,
    Kibibytes,
    LabelCount,
    LatencyMicroseconds,
    Method,
    ProcessorName,
    SampleIdentity,
    StudentKind,
    ThreadCount,
    Unit,
)


class Deployment(FrozenRecord):
    sample: SampleIdentity
    support: ClassSupport
    dataset: Dataset
    labels: LabelCount
    model_size: Kibibytes
    single_flow: LatencyMicroseconds
    batched_flow: LatencyMicroseconds
    processor: ProcessorName


class DeploymentInputs(FrozenRecord):
    unit: UnitInputs
    processor: ProcessorName


class Latency(FrozenRecord):
    single_flow: LatencyMicroseconds
    batched_flow: LatencyMicroseconds


@step
def time_student(student: TreeModel, flows: FlowMatrix) -> Latency:
    settings, thread = study_config().deployment, ThreadCount(1)
    for row in range(settings.warm_up_flows):
        _ = student.predict_with_threads(flows[[row % len(flows)]], thread)
    spent: list[np.float64] = []
    for row in range(settings.timed_flows):
        single = flows[[row % len(flows)]]
        started = time.perf_counter()
        _ = student.predict_with_threads(single, thread)
        spent.append(np.float64(time.perf_counter() - started))
    started = time.perf_counter()
    _ = student.predict_with_threads(flows, thread)
    together = (time.perf_counter() - started) / len(flows)
    return Latency(
        single_flow=LatencyMicroseconds(np.median(spent) * Unit.MICROSECONDS_PER_SECOND),
        batched_flow=LatencyMicroseconds(together * Unit.MICROSECONDS_PER_SECOND),
    )


@stage
def measure_deployment(inputs: UnitInputs) -> Deployment:
    unit = inputs.unit
    draw = draw_sites(unit.layout)
    if draw.sample.data != inputs.data:
        raise DataIntegrityError(f"Input change before deployment {unit.layout}")
    targets = fuse_answers(prepare_fusion(unit, draw), unit.method).unlabeled
    student = distill(draw.federation.recipient, targets, unit.layout.seed, StudentKind.TREES)
    latency = time_student(student, draw.test.flows)
    return Deployment(
        sample=draw.sample,
        support=ClassSupport(
            classes=draw.federation.classes,
            benign=draw.federation.benign,
            critical=draw.federation.critical,
            totals=tuple(FlowCount(count.item()) for count in np.bincount(draw.test.classes)),
        ),
        dataset=unit.layout.dataset,
        labels=unit.layout.labels,
        model_size=student.size(),
        single_flow=latency.single_flow,
        batched_flow=latency.batched_flow,
        processor=processor_name(),
    )


def deployment_units() -> tuple[WorkUnit, ...]:
    settings = study_config()
    return tuple(
        WorkUnit(
            layout=site_layout(
                dataset,
                ConditionName(Condition.STANDARD),
                labels,
                min(settings.experiments.chosen_seeds()),
            ),
            method=Method.TOMOTAX,
            attack=None,
        )
        for dataset in Dataset
        for labels in settings.experiments.labels_per_class
    )


@stage
def measure_deployments() -> tuple[Deployment, ...]:
    return tuple(
        reuse(
            CachedStage.DEPLOYMENT,
            DeploymentInputs(unit=inputs, processor=processor_name()),
            Deployment,
            lambda inputs=inputs: measure_deployment(inputs),
        )
        for inputs in map(unit_inputs, deployment_units())
    )
