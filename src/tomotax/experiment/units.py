from collections.abc import Sequence
from dataclasses import replace

from tomotax.config import study_config
from tomotax.core.fusion import fuse, fuse_cauchy
from tomotax.core.label_maps import estimate_shift, smoothed_label_map, transported_label_map
from tomotax.datasets.sites import SiteLayout, site_layout
from tomotax.federation.attacks import AttackPlan
from tomotax.federation.baselines import multiply_experts
from tomotax.federation.recipient import FusionRule
from tomotax.types import (
    Attack,
    Condition,
    ConditionName,
    ConfigurationError,
    Dataset,
    Defense,
    EvidenceSource,
    FrozenRecord,
    LabelCount,
    MapRefinement,
    Method,
    PriorMode,
    Share,
    SiteCount,
    StudentKind,
    Study,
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

    def trained_attack(self) -> AttackPlan | None:
        if self.attack is None or self.attack.is_answer_rule():
            return None
        ignores_updates = evidence_source(self.method) is EvidenceSource.TREES
        if ignores_updates and self.attack.kind is Attack.REVERSED_UPDATES:
            return None
        return self.attack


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


def evidence_source(method: Method) -> EvidenceSource:
    needs_representation = method in {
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
    return EvidenceSource.SHARED if needs_representation else EvidenceSource.TREES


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
    if evidence_source(method) is EvidenceSource.SHARED or method in {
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


def _selected[Choice: (Dataset, LabelCount)](
    study: Study, available: tuple[Choice, ...], chosen: Choice | None
) -> tuple[Choice, ...]:
    if chosen is None:
        return available
    if chosen not in available:
        raise ConfigurationError(f"The {study} study does not cover {chosen}")
    return (chosen,)


def study_layouts(
    study: Study, dataset: Dataset | None, labels: LabelCount | None
) -> tuple[SiteLayout, ...]:
    settings = study_config().studies[study]
    datasets, counts = tuple(settings.conditions), settings.labels_per_class
    return tuple(
        site_layout(chosen, condition, count, seed)
        for chosen in _selected(study, datasets, dataset)
        for condition in settings.conditions[chosen]
        for count in _selected(study, counts, labels)
        for seed in study_config().experiments.chosen_seeds()
    )


def study_units(
    study: Study, dataset: Dataset | None, labels: LabelCount | None
) -> tuple[WorkUnit, ...]:
    if study is Study.ROBUSTNESS:
        if labels is not None:
            raise ConfigurationError(f"The {study} study has a fixed label count")
        return _robustness_units(dataset)
    return tuple(
        WorkUnit(layout=layout, method=method, attack=None)
        for layout in study_layouts(study, dataset, labels)
        for method in study_config().studies[study].methods
    )


def attack_plans(dishonest: Sequence[SiteCount]) -> tuple[AttackPlan | None, ...]:
    plans = [AttackPlan(kind=kind, dishonest=count) for count in dishonest for kind in Attack]
    return (None, *(plan for plan in plans if plan.has_enough_peers()))


def _robustness_units(dataset: Dataset | None) -> tuple[WorkUnit, ...]:
    settings = study_config().robustness
    return tuple(
        WorkUnit(
            layout=SiteLayout(
                dataset=chosen,
                condition=ConditionName(Condition.STANDARD),
                peers=cohort.peers,
                labels=labels,
                seed=seed,
            ),
            method=method,
            attack=plan,
        )
        for chosen in _selected(Study.ROBUSTNESS, tuple(settings.cohorts), dataset)
        for cohort in settings.cohorts[chosen]
        for labels in settings.labels_per_class
        for plan in attack_plans(cohort.dishonest)
        for seed in study_config().experiments.chosen_seeds()
        for method in settings.methods
    )
