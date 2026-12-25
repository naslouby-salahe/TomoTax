import time

import numpy as np

from tomotax.config import study_config
from tomotax.datasets.sites import SiteLayout, draw_sites
from tomotax.datasets.taxonomies import usual_peers
from tomotax.experiment.evidence import shared_evidence
from tomotax.experiment.peer_methods import WorkUnit, fuse_evidence
from tomotax.experiment.runs import UnitInputs, unit_inputs
from tomotax.learning.local_prior import local_prior
from tomotax.learning.student import distill
from tomotax.learning.trees import TreeModel
from tomotax.runtime.logs import stage, step
from tomotax.runtime.resources import processor_name
from tomotax.runtime.reuse import reuse
from tomotax.types import (
    CachedStage,
    Dataset,
    FlowMatrix,
    FrozenRecord,
    Kibibytes,
    LabelCount,
    LatencyMicroseconds,
    Method,
    ProcessorName,
    ThreadCount,
    Unit,
)


class Deployment(FrozenRecord):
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
def measure_deployment(unit: WorkUnit) -> Deployment:
    draw = draw_sites(unit.layout)
    evidence = shared_evidence(unit.layout, draw)
    prior = local_prior(evidence, draw.federation.recipient.classes)
    targets = fuse_evidence(unit, draw, evidence, prior).unlabeled
    student = distill(draw.federation.recipient, targets, unit.layout.seed)
    latency = time_student(student, draw.test.flows)
    return Deployment(
        dataset=unit.layout.dataset,
        labels=unit.layout.labels,
        model_size=student.size(),
        single_flow=latency.single_flow,
        batched_flow=latency.batched_flow,
        processor=processor_name(),
    )


@stage
def measure_deployments() -> tuple[Deployment, ...]:
    settings = study_config()
    units = [
        WorkUnit(
            layout=SiteLayout(
                dataset=dataset,
                labels=labels,
                seed=min(settings.experiments.development_seeds),
                peers=usual_peers(dataset),
            ),
            method=Method.TOMOTAX,
            attack=None,
        )
        for dataset in Dataset
        for labels in settings.experiments.labels_per_class
    ]
    return tuple(
        reuse(
            CachedStage.DEPLOYMENT,
            DeploymentInputs(unit=unit_inputs(unit), processor=processor_name()),
            Deployment,
            lambda unit=unit: measure_deployment(unit),
        )
        for unit in units
    )
