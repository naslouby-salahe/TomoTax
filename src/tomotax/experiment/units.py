from dataclasses import replace

from tomotax.attacks.plans import AttackPlan
from tomotax.baselines.product_of_experts import multiply_experts
from tomotax.config import study_config
from tomotax.core.fusion import fuse, fuse_cauchy
from tomotax.core.label_maps import smoothed_label_map, transported_label_map
from tomotax.core.label_shift import estimate_shift
from tomotax.datasets.sites import SiteLayout
from tomotax.federation.recipient import FusionRule
from tomotax.types import (
    ConditionName,
    Defense,
    FrozenRecord,
    MapRefinement,
    Method,
    PriorMode,
    Share,
    StudentKind,
    TrainingChange,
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


def training_change(method: Method) -> TrainingChange | None:
    match method:
        case Method.WITH_REPRESENTATION_GATE:
            return TrainingChange.WITH_REPRESENTATION_GATE
        case Method.NO_UPDATE_CLIPPING:
            return TrainingChange.WITHOUT_UPDATE_CLIPPING
        case Method.NO_PRIOR_ADJUSTMENT:
            return TrainingChange.WITHOUT_PRIOR_ADJUSTMENT
        case _:
            return None


def peer_tree_share(method: Method) -> Share:
    match method:
        case Method.PEER_HEADS_ONLY:
            return Share(0)
        case Method.WITH_PEER_HEADS:
            return study_config().peer_models.blended_tree_share
        case _:
            return Share(1)


def is_tree_only_method(method: Method) -> bool:
    return method not in {
        Method.SHARED_REPRESENTATION,
        Method.SELF_DISTILLATION,
        Method.STACKING,
        Method.STACKING_DISTILLED,
        Method.WITH_SHARED_PROBE,
        Method.NO_LOCAL_TREES,
        Method.WITH_PEER_HEADS,
        Method.PEER_HEADS_ONLY,
        Method.WITH_REPRESENTATION_GATE,
        Method.NO_UPDATE_CLIPPING,
        Method.NO_PRIOR_ADJUSTMENT,
    }


def own_tree_shares(method: Method) -> tuple[Share, ...]:
    match method:
        case Method.NO_LOCAL_TREES:
            return (Share(0),)
        case (
            Method.WITH_SHARED_PROBE
            | Method.SELF_DISTILLATION
            | Method.WITH_PEER_HEADS
            | Method.PEER_HEADS_ONLY
            | Method.WITH_REPRESENTATION_GATE
            | Method.NO_UPDATE_CLIPPING
            | Method.NO_PRIOR_ADJUSTMENT
        ):
            return study_config().local_prior.tree_shares
        case _:
            return (Share(1),)


def student_kind(method: Method) -> StudentKind:
    match method:
        case Method.TOMOTAX_FULL_DISTRIBUTION:
            return StudentKind.FULL_DISTRIBUTION
        case Method.NO_CERTAINTY_WEIGHTS:
            return StudentKind.EVEN_WEIGHTS
        case Method.NO_LABELED_ANCHORS:
            return StudentKind.UNLABELED_ONLY
        case _:
            return StudentKind.TREES


def prior_mode(method: Method) -> PriorMode:
    if not is_tree_only_method(method) or method in {
        Method.PRODUCT_OF_EXPERTS,
        Method.NO_PRIOR_ADAPTATION,
    }:
        return PriorMode.RAW
    return PriorMode.SELF_DISTILLED


def fusion_rule(method: Method) -> FusionRule:
    full = FusionRule(
        fuse_cauchy,
        transported_label_map,
        None,
        Defense.WEIGHTS_AND_CHECK,
        MapRefinement.TRUST_WEIGHTED_EM,
    )
    undefended = replace(full, defense=Defense.NONE)
    changed = {
        Method.PRODUCT_OF_EXPERTS: replace(
            undefended, combine=multiply_experts, refinement=MapRefinement.NONE
        ),
        Method.NO_DEFENSE: undefended,
        Method.DECLARED_LABEL_MAPS: replace(undefended, refinement=MapRefinement.NONE),
        Method.INFORMATIVE_WEIGHTS: replace(full, defense=Defense.WEIGHTS),
        Method.WITH_LABEL_SHIFT: replace(full, estimate_shift=estimate_shift),
        Method.SMOOTHED_LABEL_MAP: replace(full, read_map=smoothed_label_map),
        Method.PRODUCT_COMBINATION: replace(full, combine=multiply_experts),
        Method.NO_CAUCHY_FUSION: replace(full, combine=fuse),
        Method.NO_MAP_REFINEMENT: replace(full, refinement=MapRefinement.NONE),
    }
    return changed.get(method, full)
