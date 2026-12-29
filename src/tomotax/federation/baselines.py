from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from tomotax.config import study_config
from tomotax.core.fusion import PeerView, limit_probabilities, smooth_prior
from tomotax.datasets.sites import Federation, HiddenLabels, PeerSite, RecipientSite
from tomotax.learning.networks import (
    Detector,
    NetworkModel,
    Schedule,
    new_detector,
    train_compact_network,
    train_detector,
)
from tomotax.learning.probe import FlowEvidence, LabeledEvidence, fit_regression, label_folds
from tomotax.learning.trees import (
    LabeledFlows,
    TreeModel,
    balanced_weights,
    to_probabilities,
    train_trees,
)
from tomotax.runtime.compute import seed_training, training_device
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    ClassVector,
    EmbeddingMatrix,
    EpochCount,
    FeatureCount,
    FlowCount,
    ItemCount,
    LabelMap,
    LogLoss,
    PriorWeight,
    Probabilities,
    RegressionStrength,
    RowIndices,
    Seed,
    Share,
    TreeRole,
)

if TYPE_CHECKING:
    from torch import Tensor


def _own_labels(recipient: RecipientSite, classes: ClassCount) -> LabeledFlows:
    return LabeledFlows(
        flows=recipient.labeled,
        classes=recipient.classes,
        weights=np.ones(len(recipient.classes)),
        class_count=classes,
    )


def train_local_trees(recipient: RecipientSite, classes: ClassCount, seed: Seed) -> TreeModel:
    return train_trees(TreeRole.LOCAL, _own_labels(recipient, classes), seed)


def train_local_network(recipient: RecipientSite, classes: ClassCount, seed: Seed) -> NetworkModel:
    return train_compact_network(_own_labels(recipient, classes), seed)


@step
def train_centralized_network(federation: Federation, hidden: HiddenLabels, seed: Seed) -> Detector:
    import torch
    from torch.nn import functional

    seed_training(seed)
    settings, device = study_config().centralized, training_device()
    recipient = federation.recipient
    flows = np.concatenate([recipient.labeled, *(peer.flows for peer in federation.peers)])
    classes = np.concatenate([recipient.classes, *hidden.peer_classes])
    limits = settings.smallest_class_weight, settings.largest_class_weight
    weights = torch.as_tensor(np.clip(balanced_weights(classes), *limits)).float().to(device)
    known = torch.as_tensor(classes).to(device)

    def loss(scores: Tensor, rows: Tensor) -> Tensor:
        losses = functional.cross_entropy(scores, known[rows], reduction="none")
        return (losses * weights[rows]).sum() / weights[rows].sum()

    detector = new_detector(FeatureCount(len(flows.T)), ClassCount(len(federation.classes)))
    schedule = Schedule(
        settings.epochs,
        settings.batch_flows,
        settings.learning_rate,
        settings.weight_decay,
        Share(0),
    )
    train_detector(detector, torch.as_tensor(flows).to(device), loss, schedule)
    return detector


@step
def train_centralized_trees(federation: Federation, hidden: HiddenLabels, seed: Seed) -> TreeModel:
    recipient = federation.recipient
    flows = np.concatenate([recipient.labeled, *(peer.flows for peer in federation.peers)])
    classes = np.concatenate([recipient.classes, *hidden.peer_classes])
    training = LabeledFlows(
        flows=flows,
        classes=classes,
        weights=np.ones(len(classes)),
        class_count=ClassCount(len(federation.classes)),
    )
    return train_trees(TreeRole.STUDENT, training, seed)


@dataclass(frozen=True, slots=True)
class ConfidentLabels:
    rows: RowIndices
    mapping: LabelMap


def match_labels(found: Probabilities, peer: PeerSite) -> ConfidentLabels | None:
    settings = study_config().fedmt
    rows = np.flatnonzero(found.max(axis=1) > settings.confident_probability)
    if not len(rows):
        return None
    counts = np.full((len(found.T), peer.group_count), settings.smallest_count, dtype=np.float64)
    np.add.at(counts, (found[rows].argmax(axis=1), peer.groups[rows]), 1)
    return ConfidentLabels(rows, counts / counts.sum(axis=1, keepdims=True))


@dataclass(frozen=True, slots=True)
class MixedLabelTraining:
    detector: Detector

    def learn_own_labels(self, recipient: RecipientSite, epochs: EpochCount) -> None:
        import torch
        from torch.nn import functional

        settings, device = study_config().fedmt, training_device()
        known = torch.as_tensor(recipient.classes).to(device)
        schedule = Schedule(
            epochs,
            FlowCount(len(recipient.classes)),
            settings.recipient_rate,
            settings.weight_decay,
            Share(1),
        )

        def loss(scores: Tensor, rows: Tensor) -> Tensor:
            return functional.cross_entropy(scores, known[rows])

        flows = torch.as_tensor(recipient.labeled).to(device)
        train_detector(self.detector, flows, loss, schedule)

    def learn_peer_groups(self, peer: PeerSite) -> FlowCount:
        import torch
        from torch.nn import functional

        settings, device = study_config().fedmt, training_device()
        found = match_labels(self.detector.predict(peer.flows), peer)
        if found is None:
            return FlowCount(0)
        label_map = torch.as_tensor(found.mapping).float().to(device)
        known = torch.as_tensor(peer.groups[found.rows]).to(device)
        schedule = Schedule(
            settings.peer_epochs,
            settings.batch_flows,
            settings.peer_rate,
            settings.weight_decay,
            Share(1),
        )

        def loss(scores: Tensor, rows: Tensor) -> Tensor:
            grouped = scores.softmax(dim=-1) @ label_map
            safe = grouped.clamp(min=settings.smallest_probability)
            return functional.nll_loss(safe.log(), known[rows])

        flows = torch.as_tensor(peer.flows[found.rows]).to(device)
        train_detector(self.detector, flows, loss, schedule)
        return FlowCount(len(found.rows))


@dataclass(frozen=True, slots=True)
class MixedLabelResult:
    detector: Detector
    transfers: ItemCount


@step
def train_fedmt(federation: Federation, seed: Seed) -> MixedLabelResult:
    import torch

    seed_training(seed)
    settings, recipient = study_config().fedmt, federation.recipient
    features = FeatureCount(len(recipient.labeled.T))
    detector = new_detector(features, ClassCount(len(federation.classes)))
    training = MixedLabelTraining(detector)
    training.learn_own_labels(recipient, settings.starting_epochs)
    transfers = 0
    for _ in range(study_config().representation.rounds):
        training.learn_own_labels(recipient, settings.recipient_epochs)
        start = detector.weights()
        combined = torch.zeros_like(start)
        accepted = 0
        for peer in federation.peers:
            detector.load(start)
            transfers += 1
            if training.learn_peer_groups(peer):
                combined += detector.weights()
                accepted += 1
                transfers += 1
        if accepted:
            detector.load(start.lerp(combined / accepted, 1 - settings.recipient_share))
    return MixedLabelResult(detector, ItemCount(transfers))


def stacked_features(evidence: FlowEvidence) -> EmbeddingMatrix:
    lowest = study_config().stacking.smallest_probability
    logs = [np.log(np.maximum(scores, lowest)) for scores in evidence.peers]
    return np.concatenate([evidence.embeddings, *logs], axis=1)


def _held_out_loss(
    features: EmbeddingMatrix, classes: ClassVector, strength: RegressionStrength
) -> LogLoss:
    lowest = study_config().stacking.smallest_probability
    losses = np.zeros(len(classes))
    for kept, held in label_folds(classes):
        found = fit_regression(features[kept], classes[kept], strength).predict_proba(
            features[held]
        )
        right = found[np.arange(len(held)), classes[held]]
        losses[held] = -np.log(np.maximum(right, lowest))
    return LogLoss(np.mean(losses))


@step
def fit_stacker(labeled: LabeledEvidence) -> Callable[[FlowEvidence], Probabilities]:
    features = stacked_features(labeled.evidence)
    strengths = study_config().stacking.regression_strengths
    best = min(strengths, key=lambda item: _held_out_loss(features, labeled.classes, item))
    model = fit_regression(features, labeled.classes, best)
    return lambda target: model.predict_proba(stacked_features(target))


def multiply_experts(
    prior: Probabilities, views: tuple[PeerView, ...], strength: PriorWeight
) -> Probabilities:
    scores = strength * np.log(smooth_prior(prior))
    for view in views:
        support = limit_probabilities(view.answers) @ np.log(view.label_map).T
        scores = scores + view.weights[:, None] * support
    return to_probabilities(scores)
