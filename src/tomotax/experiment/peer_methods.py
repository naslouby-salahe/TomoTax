from dataclasses import dataclass

from tomotax.baselines.stacking import stack_peers
from tomotax.config import study_config
from tomotax.core.label_maps import limit_entries
from tomotax.core.label_shift import correct_prior
from tomotax.datasets.sites import SiteDraw
from tomotax.experiment.evidence import shared_evidence
from tomotax.experiment.units import (
    WorkUnit,
    fusion_rule,
    own_tree_shares,
    prior_mode,
    student_kind,
)
from tomotax.federation.recipient import FusedFlows, FusionTask, fuse_peers
from tomotax.learning.local_prior import LocalPrior, local_prior
from tomotax.learning.probe import LabeledEvidence
from tomotax.learning.student import distill, distill_network
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    Kibibytes,
    Method,
    PriorMode,
    Probabilities,
    Seed,
    StudentKind,
)


@dataclass(frozen=True, slots=True)
class Prediction:
    probabilities: Probabilities
    exchanged: Kibibytes


def _adapt_prior(draw: SiteDraw, prior: LocalPrior, seed: Seed) -> LocalPrior:
    share = study_config().local_prior.adapted_share
    recipient = draw.federation.recipient
    student = distill(recipient, prior.unlabeled, seed, StudentKind.TREES)
    return LocalPrior(
        labeled=prior.labeled,
        unlabeled=(1 - share) * prior.unlabeled + share * student.predict(recipient.unlabeled),
        test=(1 - share) * prior.test + share * student.predict(draw.test.flows),
    )


@step
def prepare_fusion(unit: WorkUnit, draw: SiteDraw) -> FusionTask:
    classes = draw.federation.recipient.classes
    evidence = shared_evidence(unit, draw)
    declared = None
    if unit.method is Method.DECLARED_LABEL_MAPS:
        declared = tuple(map(limit_entries, draw.hidden.label_maps))
    prior = local_prior(evidence, classes, own_tree_shares(unit.method))
    if prior_mode(unit.method) is PriorMode.SELF_DISTILLED:
        prior = _adapt_prior(draw, prior, unit.layout.seed)
    return FusionTask(
        evidence=evidence,
        prior=prior,
        classes=classes,
        class_count=ClassCount(len(draw.federation.classes)),
        declared=declared,
    )


def fuse_answers(task: FusionTask, method: Method) -> FusedFlows:
    return fuse_peers(task, fusion_rule(method))


@step
def predict_with_peers(unit: WorkUnit, draw: SiteDraw) -> Prediction:
    task = prepare_fusion(unit, draw)
    evidence = task.evidence
    labeled = LabeledEvidence(evidence.labeled, task.classes, task.class_count)
    exchanged = Kibibytes(evidence.round_traffic + evidence.peer_model_size)
    match unit.method:
        case Method.SHARED_REPRESENTATION:
            return Prediction(evidence.test.own.probed, evidence.round_traffic)
        case Method.STACKING:
            return Prediction(stack_peers(labeled, evidence.test), exchanged)
        case Method.TOMOTAX_TEACHER:
            return Prediction(fuse_answers(task, unit.method).test, exchanged)
        case Method.SELF_DISTILLATION:
            targets, exchanged = task.prior.unlabeled, evidence.round_traffic
        case Method.STACKING_DISTILLED:
            targets = stack_peers(labeled, evidence.unlabeled)
        case Method.TOMOTAX_PRIOR_CORRECTED:
            targets = correct_prior(fuse_answers(task, unit.method).unlabeled)
        case _:
            targets = fuse_answers(task, unit.method).unlabeled
    recipient, seed = draw.federation.recipient, unit.layout.seed
    if unit.method is Method.NETWORK_STUDENT:
        student = distill_network(recipient, targets, seed)
    else:
        student = distill(recipient, targets, seed, student_kind(unit.method))
    return Prediction(student.predict(draw.test.flows), exchanged)
