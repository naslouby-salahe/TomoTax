from dataclasses import replace

from tomotax.attacks.plans import AttackPlan
from tomotax.baselines.product_of_experts import multiply_experts
from tomotax.config import study_config
from tomotax.core.fusion import fuse
from tomotax.core.label_maps import smoothed_label_map, transported_label_map
from tomotax.core.label_shift import estimate_shift
from tomotax.datasets.sites import SiteLayout
from tomotax.federation.recipient import FusionRule
from tomotax.types import (
    ConditionName,
    Defense,
    FrozenRecord,
    Method,
    Share,
    StudentKind,
    TrainingPart,
)


class WorkUnit(FrozenRecord):
    layout: SiteLayout
    method: Method
    attack: AttackPlan | None

    def condition(self) -> ConditionName:
        peers = self.layout.peers
        if self.attack is not None:
            return ConditionName(f"{self.attack.describe()} of {peers} peers")
        if self.layout.condition in study_config().conditions.taxonomies:
            return self.layout.condition
        if not self.layout.has_usual_peers():
            return ConditionName(f"{peers} peers")
        return self.layout.condition


def left_out_of_training(method: Method) -> TrainingPart | None:
    match method:
        case (
            Method.NO_REPRESENTATION_GATE
            | Method.NO_GATE_OR_PEER_HEADS
            | Method.PRODUCT_FROM_PEER_TREES
        ):
            return TrainingPart.REPRESENTATION_GATE
        case Method.NO_UPDATE_CLIPPING:
            return TrainingPart.UPDATE_CLIPPING
        case Method.NO_PRIOR_ADJUSTMENT:
            return TrainingPart.PRIOR_ADJUSTMENT
        case _:
            return None


def peer_tree_share(method: Method) -> Share:
    match method:
        case Method.NO_PEER_TREES:
            return Share(0)
        case Method.NO_PEER_HEADS | Method.NO_GATE_OR_PEER_HEADS | Method.PRODUCT_FROM_PEER_TREES:
            return Share(1)
        case _:
            return study_config().peer_models.tree_share


def own_tree_shares(method: Method) -> tuple[Share, ...]:
    match method:
        case Method.NO_LOCAL_TREES:
            return (Share(0),)
        case Method.NO_PROBE:
            return (Share(1),)
        case _:
            return study_config().local_prior.tree_shares


def student_kind(method: Method) -> StudentKind:
    match method:
        case Method.NO_CERTAINTY_WEIGHTS:
            return StudentKind.EVEN_WEIGHTS
        case Method.NO_LABELED_ANCHORS:
            return StudentKind.UNLABELED_ONLY
        case _:
            return StudentKind.TREES


def fusion_rule(method: Method) -> FusionRule:
    full = FusionRule(fuse, transported_label_map, estimate_shift, Defense.WEIGHTS_AND_CHECK)
    undefended = replace(full, defense=Defense.NONE)
    product = replace(undefended, combine=multiply_experts, estimate_shift=None)
    changed = {
        Method.PRODUCT_OF_EXPERTS: product,
        Method.PRODUCT_FROM_PEER_TREES: product,
        Method.NO_DEFENSE: undefended,
        Method.DECLARED_LABEL_MAPS: undefended,
        Method.INFORMATIVE_WEIGHTS: replace(full, defense=Defense.WEIGHTS),
        Method.NO_LABEL_SHIFT: replace(full, estimate_shift=None),
        Method.SMOOTHED_LABEL_MAP: replace(full, read_map=smoothed_label_map),
        Method.PRODUCT_COMBINATION: replace(full, combine=multiply_experts),
    }
    return changed.get(method, full)
