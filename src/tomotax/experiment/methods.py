from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np

from tomotax.config import study_config
from tomotax.core.label_maps import correct_prior, limit_entries, transported_label_map
from tomotax.datasets.sites import RecipientSite, SiteDraw
from tomotax.experiment.evidence import PeerEvidence, shared_evidence
from tomotax.experiment.units import (
    WorkUnit,
    fusion_rule,
    own_tree_shares,
    prior_mode,
    student_kind,
)
from tomotax.federation.baselines import (
    fit_stacker,
    train_centralized_network,
    train_centralized_trees,
    train_fedmt,
    train_local_network,
    train_local_trees,
)
from tomotax.federation.recipient import FusedFlows, FusionRule, FusionTask, fuse_peers
from tomotax.federation.rounds import weight_size
from tomotax.learning.probe import (
    FlowEvidence,
    LabeledEvidence,
    LocalPrior,
    SharedEvidence,
    label_folds,
    local_prior,
    log_loss,
)
from tomotax.learning.student import distill, distill_network
from tomotax.learning.trees import LabeledFlows, train_trees
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    ClassVector,
    FlowMatrix,
    ItemCount,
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
    Unit,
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


@dataclass(frozen=True, slots=True)
class PriorRecipe:
    mode: PriorMode
    shares: tuple[Share, ...]


class PeerWork:
    def __init__(self, draw: SiteDraw) -> None:
        self.evidence: PeerEvidence = PeerEvidence(draw)
        self.priors: dict[PriorRecipe, LocalPrior] = {}
        self.current: SharedEvidence | None = None
        self.stacker: Callable[[FlowEvidence], Probabilities] | None = None
        self.fused: dict[FusionRule, FusedFlows] = {}
        self.prior: LocalPrior | None = None

    def prepare(self, unit: WorkUnit) -> FusionTask:
        draw = self.evidence.draw
        classes = draw.federation.recipient.classes
        evidence = shared_evidence(unit, draw, self.evidence)
        if evidence is not self.current:
            if self.current is None or self.current.labeled.own is not evidence.labeled.own:
                self.priors.clear()
            self.current = evidence
            self.stacker = None
            self.fused.clear()
        mode, shares = prior_mode(unit.method), own_tree_shares(unit.method)
        key = PriorRecipe(mode, shares)
        if key not in self.priors:
            prior = local_prior(evidence, classes, shares)
            if mode is PriorMode.SELF_DISTILLED:
                prior = _adapt_prior(draw, prior, unit.layout.seed)
            self.priors[key] = prior
        declared = None
        if unit.method is Method.DECLARED_LABEL_MAPS:
            declared = tuple(map(limit_entries, draw.hidden.label_maps))
        return FusionTask(
            evidence, self.priors[key], classes, ClassCount(len(draw.federation.classes)), declared
        )

    def stacked(self, task: FusionTask, target: FlowEvidence) -> Probabilities:
        if self.stacker is None:
            self.stacker = fit_stacker(
                LabeledEvidence(task.evidence.labeled, task.classes, task.class_count)
            )
        return self.stacker(target)

    def fusion(self, task: FusionTask, method: Method) -> FusedFlows:
        if task.declared is not None:
            return fuse_answers(task, method)
        if self.prior is not task.prior:
            self.prior = task.prior
            self.fused.clear()
        rule = fusion_rule(method)
        if rule not in self.fused:
            found = fuse_peers(task, rule)
            self.fused[rule] = FusedFlows(cache(found.for_student), found.for_teacher)
        return self.fused[rule]


@step
def prepare_fusion(unit: WorkUnit, draw: SiteDraw) -> FusionTask:
    return PeerWork(draw).prepare(unit)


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
def predict_with_peers(unit: WorkUnit, draw: SiteDraw, work: PeerWork | None = None) -> Prediction:
    active = work if work is not None and work.evidence.draw is draw else PeerWork(draw)
    return _predict(unit, active)


def _predict(unit: WorkUnit, active: PeerWork) -> Prediction:
    draw = active.evidence.draw
    task = active.prepare(unit)
    evidence = task.evidence
    exchanged = Kibibytes(evidence.round_traffic + evidence.peer_model_size)
    match unit.method:
        case Method.SHARED_REPRESENTATION:
            return Prediction(evidence.test.own.probed, evidence.round_traffic)
        case Method.STACKING:
            return Prediction(active.stacked(task, evidence.test), exchanged)
        case Method.TOMOTAX_TEACHER:
            return Prediction(active.fusion(task, unit.method).test, exchanged)
        case Method.SELF_DISTILLATION:
            targets, exchanged = task.prior.unlabeled, evidence.round_traffic
        case Method.STACKING_DISTILLED:
            targets = active.stacked(task, evidence.unlabeled)
        case Method.TOMOTAX_PRIOR_CORRECTED:
            targets = correct_prior(active.fusion(task, unit.method).unlabeled)
        case _:
            targets = active.fusion(task, unit.method).unlabeled
    recipient, seed = draw.federation.recipient, unit.layout.seed
    if unit.method is Method.TOMOTAX_SPECIALISTS:
        targets = resolve_collisions(task, recipient, targets, seed)
    if unit.method is Method.NETWORK_STUDENT:
        student = distill_network(recipient, targets, seed)
    else:
        student = distill(recipient, targets, seed, student_kind(unit.method))
    return Prediction(student.predict(draw.test.flows), exchanged)


class PredictionBatch:
    def __init__(self, draw: SiteDraw) -> None:
        self.draw: SiteDraw = draw
        self.peers: PeerWork = PeerWork(draw)


@step
def predict_test_flows(unit: WorkUnit, draw: SiteDraw, work: PeerWork | None = None) -> Prediction:
    recipient, flows = draw.federation.recipient, draw.test.flows
    classes, seed = ClassCount(len(draw.federation.classes)), unit.layout.seed
    match unit.method:
        case Method.LOCAL_NETWORK:
            found = train_local_network(recipient, classes, seed).predict(flows)
        case Method.LOCAL_TREES:
            found = train_local_trees(recipient, classes, seed).predict(flows)
        case Method.CENTRALIZED_NETWORK:
            found = train_centralized_network(draw.federation, draw.hidden, seed).predict(flows)
        case Method.CENTRALIZED_TREES:
            found = train_centralized_trees(draw.federation, draw.hidden, seed).predict(flows)
        case Method.FEDMT:
            result = train_fedmt(draw.federation, seed)
            weights = ItemCount(result.detector.weights().numel() * result.transfers)
            return Prediction(result.detector.predict(flows), weight_size(weights))
        case _:
            return predict_with_peers(unit, draw, work)
    return Prediction(found, Kibibytes(0))


def pooling_traffic(draw: SiteDraw, method: Method) -> Kibibytes:
    if method not in {Method.CENTRALIZED_NETWORK, Method.CENTRALIZED_TREES}:
        return Kibibytes(0)
    uploads = zip(draw.federation.peers, draw.hidden.peer_classes, strict=True)
    return Kibibytes(
        sum(peer.flows.nbytes + labels.nbytes for peer, labels in uploads) / Unit.BYTES_PER_KIBIBYTE
    )
