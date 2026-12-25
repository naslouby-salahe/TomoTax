from dataclasses import dataclass

from tomotax.baselines.local import train_local_network, train_local_trees
from tomotax.baselines.product_of_experts import multiply_experts
from tomotax.baselines.stacking import stack_peers
from tomotax.core.fusion import fuse
from tomotax.core.label_maps import transported_label_map
from tomotax.core.label_shift import estimate_shift
from tomotax.datasets.sites import SiteDraw, SiteLayout
from tomotax.experiment.evidence import shared_evidence
from tomotax.federation.recipient import FusionRule, FusionTask, fuse_peers
from tomotax.learning.local_prior import local_prior
from tomotax.learning.probe import LabeledEvidence
from tomotax.learning.student import distill
from tomotax.runtime.logs import step
from tomotax.types import ClassCount, Defense, FrozenRecord, Kibibytes, Method, Probabilities


class WorkUnit(FrozenRecord):
    layout: SiteLayout
    method: Method


@dataclass(frozen=True, slots=True)
class Prediction:
    probabilities: Probabilities
    exchanged: Kibibytes


def _fusion_rule(method: Method) -> FusionRule:
    match method:
        case Method.PRODUCT_OF_EXPERTS:
            return FusionRule(multiply_experts, transported_label_map, None, Defense.NONE)
        case Method.NO_DEFENSE:
            defense = Defense.NONE
        case Method.INFORMATIVE_WEIGHTS:
            defense = Defense.WEIGHTS
        case _:
            defense = Defense.WEIGHTS_AND_CHECK
    return FusionRule(fuse, transported_label_map, estimate_shift, defense)


def _predict_with_peers(unit: WorkUnit, draw: SiteDraw) -> Prediction:
    evidence = shared_evidence(unit.layout, draw)
    classes, seed = draw.federation.recipient.classes, unit.layout.seed
    if unit.method is Method.SHARED_REPRESENTATION:
        return Prediction(evidence.test.own.probed, evidence.round_traffic)
    count = ClassCount(len(draw.federation.classes))
    labeled = LabeledEvidence(evidence.labeled, classes, count)
    exchanged = Kibibytes(evidence.round_traffic + evidence.peer_model_size)
    if unit.method is Method.STACKING:
        return Prediction(stack_peers(labeled, evidence.test), exchanged)
    prior = local_prior(evidence, classes)
    match unit.method:
        case Method.SELF_DISTILLATION:
            targets, exchanged = prior.unlabeled, evidence.round_traffic
        case Method.STACKING_DISTILLED:
            targets = stack_peers(labeled, evidence.unlabeled)
        case _:
            task = FusionTask(evidence, prior, classes, count)
            fused = fuse_peers(task, _fusion_rule(unit.method))
            if unit.method is Method.TOMOTAX_TEACHER:
                return Prediction(fused.test, exchanged)
            targets = fused.unlabeled
    student = distill(draw.federation.recipient, targets, seed)
    return Prediction(student.predict(draw.test.flows), exchanged)


@step
def predict_test_flows(unit: WorkUnit, draw: SiteDraw) -> Prediction:
    recipient, flows = draw.federation.recipient, draw.test.flows
    classes, seed = ClassCount(len(draw.federation.classes)), unit.layout.seed
    match unit.method:
        case Method.LOCAL_NETWORK:
            found = train_local_network(recipient, classes, seed).predict(flows)
        case Method.LOCAL_TREES:
            found = train_local_trees(recipient, classes, seed).predict(flows)
        case _:
            return _predict_with_peers(unit, draw)
    return Prediction(found, Kibibytes(0))
