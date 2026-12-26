from dataclasses import dataclass

import numpy as np

from tomotax.baselines.stacking import stack_peers
from tomotax.config import study_config
from tomotax.core.label_maps import limit_entries, transported_label_map
from tomotax.core.label_shift import correct_prior
from tomotax.datasets.sites import RecipientSite, SiteDraw
from tomotax.experiment.evidence import shared_evidence
from tomotax.experiment.units import (
    WorkUnit,
    fusion_rule,
    own_tree_shares,
    prior_mode,
    student_kind,
)
from tomotax.federation.recipient import FusedFlows, FusionTask, fuse_peers
from tomotax.learning.local_prior import LocalPrior, local_prior, log_loss
from tomotax.learning.probe import LabeledEvidence, label_folds
from tomotax.learning.student import distill, distill_network
from tomotax.learning.trees import LabeledFlows, train_trees
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    ClassVector,
    FlowMatrix,
    Kibibytes,
    Method,
    PriorMode,
    Probabilities,
    RowIndices,
    Seed,
    Share,
    SpecialistKind,
    StudentKind,
    TreeRole,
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


@dataclass(frozen=True, slots=True)
class _Specialist:
    site: RecipientSite
    group: ClassVector
    seed: Seed

    def predict(self, kind: SpecialistKind, rows: RowIndices, flows: FlowMatrix) -> Probabilities:
        from sklearn.ensemble import ExtraTreesClassifier

        kept = rows[np.isin(self.site.classes[rows], self.group)]
        features = self.site.labeled[kept]
        classes = self.site.classes[kept]
        if kind is SpecialistKind.FOREST:
            settings = study_config().student
            forest = ExtraTreesClassifier(
                n_estimators=settings.specialist_trees,
                random_state=settings.specialist_seed,
                n_jobs=1,
            )
            return forest.fit(features, classes).predict_proba(flows)
        training = LabeledFlows(
            features,
            np.searchsorted(self.group, classes),
            np.ones(len(kept)),
            ClassCount(len(self.group)),
        )
        return train_trees(TreeRole.LOCAL, training, self.seed).predict(flows)


@dataclass(frozen=True, slots=True)
class _Blend:
    kind: SpecialistKind
    share: Share


@dataclass(frozen=True, slots=True)
class _Fold:
    kept: RowIndices
    held: RowIndices


def _collisions(task: FusionTask, rows: RowIndices) -> tuple[ClassVector, ...]:
    codes = [
        transported_label_map(task.labeled_answers(peer, rows)).argmax(axis=1)
        for peer in task.evidence.labeled.peers
    ]
    if not codes:
        return ()
    _, ids, sizes = np.unique(
        np.stack(codes, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    return tuple(np.flatnonzero(np.equal(ids, index)) for index in np.flatnonzero(sizes > 1))


def _choose_specialist(
    model: _Specialist, prior: Probabilities, folds: tuple[_Fold, ...]
) -> _Blend | None:
    settings = study_config().label_maps
    site, group = model.site, model.group
    inside = np.isin(site.classes, group)
    truth = np.searchsorted(group, site.classes[inside])
    local = prior[inside][:, group]
    local = local / local.sum(axis=1, keepdims=True)
    best = log_loss(local, truth)
    hits = np.count_nonzero(np.equal(local.argmax(axis=1), truth))
    choice = None
    for kind in SpecialistKind:
        held_out = np.empty((len(site.classes), len(group)), dtype=np.float64)
        for fold in folds:
            held_out[fold.held] = model.predict(kind, fold.kept, site.labeled[fold.held])
        predicted = held_out[inside]
        for share in settings.refinement_shares:
            candidate = (1 - share) * local + share * predicted
            cost = log_loss(candidate, truth)
            if (
                cost < best - settings.refinement_margin
                and np.count_nonzero(np.equal(candidate.argmax(axis=1), truth)) >= hits
            ):
                best = cost
                choice = _Blend(kind, share)
    return choice


def _redistribute(
    targets: Probabilities, conditional: Probabilities, share: Share
) -> Probabilities:
    mass = targets.sum(axis=1, keepdims=True)
    fractions = np.divide(targets, mass, out=np.zeros_like(targets), where=mass > 0)
    margin = np.diff(np.sort(fractions, axis=1), axis=1)[:, -1:]
    weight = share * (1 - margin)
    return (1 - weight) * targets + weight * mass * conditional


@step
def resolve_collisions(
    task: FusionTask, site: RecipientSite, targets: Probabilities, seed: Seed
) -> Probabilities:
    rows = np.arange(len(task.classes))
    groups = _collisions(task, rows)
    if not groups:
        return targets
    folds = tuple(_Fold(kept, held) for kept, held in label_folds(task.classes))
    for fold in folds:
        found = _collisions(task, fold.kept)
        groups = tuple(
            group for group in groups if any(np.array_equal(group, item) for item in found)
        )
    result = targets.copy()
    for group in groups:
        model = _Specialist(site, group, seed)
        blend = _choose_specialist(model, task.prior.labeled, folds)
        if blend is not None:
            predicted = model.predict(blend.kind, rows, site.unlabeled)
            result[:, group] = _redistribute(targets[:, group], predicted, blend.share)
    return result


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
    if unit.method is Method.TOMOTAX_SPECIALISTS:
        targets = resolve_collisions(task, recipient, targets, seed)
    if unit.method is Method.NETWORK_STUDENT:
        student = distill_network(recipient, targets, seed)
    else:
        student = distill(recipient, targets, seed, student_kind(unit.method))
    return Prediction(student.predict(draw.test.flows), exchanged)
