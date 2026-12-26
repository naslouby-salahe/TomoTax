from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from tomotax.config import study_config
from tomotax.core.defense import (
    check_against_own_model,
    disagreement,
    informative_weight,
    usual_disagreement,
)
from tomotax.core.fusion import Combiner, PeerView
from tomotax.core.label_maps import (
    LabeledAnswers,
    UnlabeledEvidence,
    anchored_label_map,
    blend_label_maps,
    smoothed_label_map,
    unlabeled_joint,
)
from tomotax.learning.local_prior import LocalPrior, log_loss
from tomotax.learning.probe import SharedEvidence, label_folds
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    ClassRatios,
    ClassVector,
    Defense,
    Disagreements,
    LabelMap,
    LogLoss,
    MapRefinement,
    PriorWeight,
    Probabilities,
    RowIndices,
    SampleWeights,
    Share,
    TrustVector,
)


@dataclass(frozen=True, slots=True)
class FusionTask:
    evidence: SharedEvidence
    prior: LocalPrior
    classes: ClassVector
    class_count: ClassCount
    declared: tuple[LabelMap, ...] | None

    def labeled_answers(self, answers: Probabilities, rows: RowIndices) -> LabeledAnswers:
        return LabeledAnswers(answers[rows], self.classes[rows], self.class_count)


@dataclass(frozen=True, slots=True)
class FusionRule:
    combine: Combiner
    read_map: Callable[[LabeledAnswers], LabelMap]
    estimate_shift: Callable[[Probabilities, LabelMap, Probabilities], ClassRatios] | None
    defense: Defense
    refinement: MapRefinement


@dataclass(frozen=True, slots=True)
class FusedFlows:
    for_student: Callable[[], Probabilities]
    for_teacher: Callable[[], Probabilities]

    @property
    def unlabeled(self) -> Probabilities:
        return self.for_student()

    @property
    def test(self) -> Probabilities:
        return self.for_teacher()


@dataclass(frozen=True, slots=True)
class PeerKnowledge:
    label_maps: tuple[LabelMap, ...]
    shifts: tuple[ClassRatios, ...]
    trust: TrustVector

    def views(self, answers: tuple[Probabilities, ...]) -> tuple[PeerView, ...]:
        return tuple(
            PeerView(given, label_map, shift, np.repeat(self.trust[[index]], len(given)))
            for index, (given, label_map, shift) in enumerate(
                zip(answers, self.label_maps, self.shifts, strict=True)
            )
        )


@dataclass(frozen=True, slots=True)
class HeldOutPart:
    rows: RowIndices
    views: tuple[PeerView, ...]


@dataclass(frozen=True, slots=True)
class FoldMaps:
    rows: RowIndices
    base: tuple[LabelMap, ...]
    refined: tuple[LabelMap, ...]


@dataclass(frozen=True, slots=True)
class RefinementContext:
    task: FusionTask
    rule: FusionRule
    knowledge: PeerKnowledge
    strength: PriorWeight


@step
def weigh_peers(task: FusionTask) -> TrustVector:
    weights: list[Share] = []
    for answers in task.evidence.labeled.peers:
        by_class, on_average = np.zeros_like(answers), np.zeros_like(answers)
        for kept, held in label_folds(task.classes):
            label_map = smoothed_label_map(task.labeled_answers(answers, kept))
            by_class[held] = label_map[task.classes[held]]
            on_average[held] = answers[kept].mean(axis=0)
        weights.append(informative_weight(answers, by_class, on_average))
    return np.array(weights)


def _know_peers(
    task: FusionTask, rule: FusionRule, trust: TrustVector, rows: RowIndices
) -> PeerKnowledge:
    peers = task.evidence.labeled.peers
    label_maps = task.declared
    if label_maps is None:
        label_maps = tuple(rule.read_map(task.labeled_answers(item, rows)) for item in peers)
    return PeerKnowledge(
        label_maps=label_maps,
        shifts=tuple(np.ones(task.class_count) for _ in peers),
        trust=trust,
    )


def _held_out_parts(
    task: FusionTask, rule: FusionRule, trust: TrustVector
) -> tuple[HeldOutPart, ...]:
    peers = task.evidence.labeled.peers
    return tuple(
        HeldOutPart(
            held, _know_peers(task, rule, trust, kept).views(tuple(item[held] for item in peers))
        )
        for kept, held in label_folds(task.classes)
    )


@step
def choose_prior_strength(
    task: FusionTask, combine: Combiner, parts: tuple[HeldOutPart, ...]
) -> PriorWeight | None:
    strengths = study_config().fusion.prior_strengths
    total = np.sum([view.weights[0] for view in parts[0].views])
    found = {strength: np.zeros_like(task.prior.labeled) for strength in strengths}
    for part in parts:
        for strength, fused in found.items():
            prior = task.prior.labeled[part.rows]
            fused[part.rows] = combine(prior, part.views, PriorWeight(strength * total))
    best = min(strengths, key=lambda strength: log_loss(found[strength], task.classes))
    if log_loss(found[best], task.classes) >= log_loss(task.prior.labeled, task.classes):
        return None
    return PriorWeight(best * total)


def _usual_limits(task: FusionTask, parts: tuple[HeldOutPart, ...]) -> tuple[Disagreements, ...]:
    return tuple(
        usual_disagreement(
            np.concatenate(
                [disagreement(task.prior.labeled[part.rows], part.views[index]) for part in parts]
            )
        )
        for index in range(len(task.evidence.labeled.peers))
    )


def _checked_views(
    own: Probabilities,
    views: tuple[PeerView, ...],
    limits: tuple[Disagreements, ...] | None,
) -> tuple[PeerView, ...]:
    if limits is None:
        return views
    return tuple(
        replace(view, weights=check_against_own_model(own, view, limit))
        for view, limit in zip(views, limits, strict=True)
    )


def _relative_weights(views: tuple[PeerView, ...], trust: TrustVector) -> tuple[SampleWeights, ...]:
    floor = study_config().fusion.smallest_denominator
    denominators = np.maximum(trust, floor)
    return tuple(
        view.weights / denominators[[index]] if trust[index] > 0 else np.zeros_like(view.weights)
        for index, view in enumerate(views)
    )


def _unlabeled_stats(
    answers: tuple[Probabilities, ...],
    beliefs: Probabilities,
    relative: tuple[SampleWeights, ...],
) -> tuple[LabelMap, ...]:
    return tuple(
        unlabeled_joint(UnlabeledEvidence(given, beliefs, weights))
        for given, weights in zip(answers, relative, strict=True)
    )


def _refined_maps(
    context: RefinementContext,
    rows: RowIndices,
    stats: tuple[LabelMap, ...],
    base: tuple[LabelMap, ...],
) -> tuple[LabelMap, ...]:
    peers = context.task.evidence.labeled.peers
    return tuple(
        anchored_label_map(context.task.labeled_answers(peers[index], rows), stats[index])
        if context.knowledge.trust[index] > 0
        else base[index]
        for index in range(len(peers))
    )


def _fold_maps(context: RefinementContext, stats: tuple[LabelMap, ...]) -> tuple[FoldMaps, ...]:
    found: list[FoldMaps] = []
    for kept, held in label_folds(context.task.classes):
        base = _know_peers(context.task, context.rule, context.knowledge.trust, kept).label_maps
        refined = _refined_maps(context, kept, stats, base)
        found.append(FoldMaps(held, base, refined))
    return tuple(found)


def _blend_loss(context: RefinementContext, folds: tuple[FoldMaps, ...], share: Share) -> LogLoss:
    peers = context.task.evidence.labeled.peers
    fused = np.zeros_like(context.task.prior.labeled)
    for fold in folds:
        maps = tuple(
            blend_label_maps(first, second, share)
            for first, second in zip(fold.base, fold.refined, strict=True)
        )
        knowledge = replace(context.knowledge, label_maps=maps)
        views = knowledge.views(tuple(peer[fold.rows] for peer in peers))
        fused[fold.rows] = context.rule.combine(
            context.task.prior.labeled[fold.rows], views, context.strength
        )
    return log_loss(fused, context.task.classes)


def _choose_refinement_share(context: RefinementContext, stats: tuple[LabelMap, ...]) -> Share:
    settings = study_config().label_maps
    folds = _fold_maps(context, stats)
    best_share = settings.refinement_shares[0]
    best_loss = _blend_loss(context, folds, best_share)
    for share in settings.refinement_shares[1:]:
        candidate = _blend_loss(context, folds, share)
        if candidate < best_loss - settings.refinement_margin:
            best_loss = candidate
            best_share = share
    return best_share


def _refine_knowledge(
    context: RefinementContext, limits: tuple[Disagreements, ...] | None
) -> PeerKnowledge:
    settings = study_config().label_maps
    task, knowledge = context.task, context.knowledge
    unlabeled = task.evidence.unlabeled.peers
    initial_views = _checked_views(task.prior.unlabeled, knowledge.views(unlabeled), limits)
    relative = _relative_weights(initial_views, knowledge.trust)
    beliefs = context.rule.combine(task.prior.unlabeled, initial_views, context.strength)
    all_rows = np.arange(len(task.classes))
    stats = _unlabeled_stats(unlabeled, beliefs, relative)
    refined = _refined_maps(context, all_rows, stats, knowledge.label_maps)
    for _ in range(settings.refinement_steps - 1):
        views = tuple(
            replace(view, label_map=label_map)
            for view, label_map in zip(initial_views, refined, strict=True)
        )
        beliefs = context.rule.combine(task.prior.unlabeled, views, context.strength)
        stats = _unlabeled_stats(unlabeled, beliefs, relative)
        refined = _refined_maps(context, all_rows, stats, knowledge.label_maps)
    share = _choose_refinement_share(context, stats)
    blended = tuple(
        blend_label_maps(first, second, share)
        for first, second in zip(knowledge.label_maps, refined, strict=True)
    )
    return replace(knowledge, label_maps=blended)


@step
def fuse_peers(task: FusionTask, rule: FusionRule) -> FusedFlows:
    evidence, prior = task.evidence, task.prior
    trust = np.ones(len(evidence.labeled.peers))
    if rule.defense is not Defense.NONE:
        trust = weigh_peers(task)
    if not trust.any():
        return FusedFlows(lambda: prior.unlabeled, lambda: prior.test)
    parts = _held_out_parts(task, rule, trust)
    strength = choose_prior_strength(task, rule.combine, parts)
    if strength is None:
        return FusedFlows(lambda: prior.unlabeled, lambda: prior.test)
    knowledge = _know_peers(task, rule, trust, np.arange(len(task.classes)))
    limits = _usual_limits(task, parts) if rule.defense is Defense.WEIGHTS_AND_CHECK else None
    if rule.refinement is MapRefinement.TRUST_WEIGHTED_EM and task.declared is None:
        knowledge = _refine_knowledge(RefinementContext(task, rule, knowledge, strength), limits)
    if rule.estimate_shift is not None:
        views = _checked_views(prior.unlabeled, knowledge.views(evidence.unlabeled.peers), limits)
        beliefs = rule.combine(prior.unlabeled, views, strength)
        estimate = rule.estimate_shift
        shifts = tuple(estimate(view.answers, view.label_map, beliefs) for view in views)
        knowledge = replace(knowledge, shifts=shifts)

    def combine(own: Probabilities, answers: tuple[Probabilities, ...]) -> Probabilities:
        return rule.combine(own, _checked_views(own, knowledge.views(answers), limits), strength)

    return FusedFlows(
        for_student=lambda: combine(prior.unlabeled, evidence.unlabeled.peers),
        for_teacher=lambda: combine(prior.test, evidence.test.peers),
    )
