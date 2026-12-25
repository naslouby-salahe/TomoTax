from dataclasses import dataclass

from tomotax.attacks.plans import AttackPlan
from tomotax.baselines.product_of_experts import multiply_experts
from tomotax.baselines.stacking import stack_peers
from tomotax.core.fusion import fuse
from tomotax.core.label_maps import limit_entries, transported_label_map
from tomotax.core.label_shift import estimate_shift
from tomotax.datasets.sites import SiteDraw, SiteLayout
from tomotax.experiment.evidence import shared_evidence
from tomotax.federation.recipient import FusedFlows, FusionRule, FusionTask, fuse_peers
from tomotax.learning.local_prior import LocalPrior, local_prior
from tomotax.learning.probe import LabeledEvidence, SharedEvidence
from tomotax.learning.student import distill
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    Condition,
    ConditionName,
    Defense,
    FrozenRecord,
    Kibibytes,
    Method,
    Probabilities,
)


class WorkUnit(FrozenRecord):
    layout: SiteLayout
    method: Method
    attack: AttackPlan | None

    def condition(self) -> ConditionName:
        peers = self.layout.peers
        if self.attack is not None:
            return ConditionName(f"{self.attack.describe()} of {peers} peers")
        if not self.layout.has_usual_peers():
            return ConditionName(f"{peers} peers")
        return ConditionName(Condition.STANDARD)


@dataclass(frozen=True, slots=True)
class Prediction:
    probabilities: Probabilities
    exchanged: Kibibytes


def _fusion_rule(method: Method) -> FusionRule:
    match method:
        case Method.PRODUCT_OF_EXPERTS:
            return FusionRule(multiply_experts, transported_label_map, None, Defense.NONE)
        case Method.NO_DEFENSE | Method.DECLARED_LABEL_MAPS:
            defense = Defense.NONE
        case Method.INFORMATIVE_WEIGHTS:
            defense = Defense.WEIGHTS
        case _:
            defense = Defense.WEIGHTS_AND_CHECK
    return FusionRule(fuse, transported_label_map, estimate_shift, defense)


@step
def fuse_evidence(
    unit: WorkUnit, draw: SiteDraw, evidence: SharedEvidence, prior: LocalPrior
) -> FusedFlows:
    classes, count = draw.federation.recipient.classes, ClassCount(len(draw.federation.classes))
    declared = None
    if unit.method is Method.DECLARED_LABEL_MAPS:
        declared = tuple(map(limit_entries, draw.hidden.label_maps))
    task = FusionTask(evidence, prior, classes, count, declared)
    return fuse_peers(task, _fusion_rule(unit.method))


@step
def predict_with_peers(unit: WorkUnit, draw: SiteDraw) -> Prediction:
    evidence = shared_evidence(unit.layout, draw, unit.attack)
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
            fused = fuse_evidence(unit, draw, evidence, prior)
            if unit.method is Method.TOMOTAX_TEACHER:
                return Prediction(fused.test, exchanged)
            targets = fused.unlabeled
    student = distill(draw.federation.recipient, targets, seed)
    return Prediction(student.predict(draw.test.flows), exchanged)
