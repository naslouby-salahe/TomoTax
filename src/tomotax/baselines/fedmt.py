from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from tomotax.config import study_config
from tomotax.datasets.sites import Federation, PeerSite, RecipientSite
from tomotax.learning.detector import Detector, Schedule, new_detector, train_detector
from tomotax.runtime.accelerator import training_device
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    EpochCount,
    FeatureCount,
    FlowCount,
    LabelMap,
    Probabilities,
    Seed,
    Share,
)

if TYPE_CHECKING:
    from torch import Tensor


def match_labels(found: Probabilities, peer: PeerSite) -> LabelMap:
    settings = study_config().fedmt
    groups = np.eye(peer.group_count)[peer.groups]
    confident = found.max(axis=1) >= settings.confident_probability
    if np.count_nonzero(confident) >= len(found.T):
        classes = np.eye(len(found.T))[found[confident].argmax(axis=1)]
        counts = classes.T @ groups[confident]
    else:
        counts = found.T @ groups
    counts = counts + settings.smallest_count
    return counts / counts.sum(axis=1, keepdims=True)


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

    def learn_peer_groups(self, peer: PeerSite) -> None:
        import torch
        from torch.nn import functional

        settings, device = study_config().fedmt, training_device()
        found = match_labels(self.detector.predict(peer.flows), peer)
        label_map = torch.as_tensor(found).float().to(device)
        known = torch.as_tensor(peer.groups).to(device)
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

        flows = torch.as_tensor(peer.flows).to(device)
        train_detector(self.detector, flows, loss, schedule)


@step
def train_fedmt(federation: Federation, seed: Seed) -> Detector:
    import torch

    _ = torch.default_generator.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    settings, recipient = study_config().fedmt, federation.recipient
    features = FeatureCount(len(recipient.labeled.T))
    detector = new_detector(features, ClassCount(len(federation.classes)))
    training = MixedLabelTraining(detector)
    training.learn_own_labels(recipient, settings.starting_epochs)
    peer_share = (1 - settings.recipient_share) / len(federation.peers)
    for _ in range(study_config().representation.rounds):
        start = detector.weights()
        training.learn_own_labels(recipient, settings.recipient_epochs)
        combined = detector.weights() * settings.recipient_share
        for peer in federation.peers:
            detector.load(start)
            training.learn_peer_groups(peer)
            combined = combined + detector.weights() * peer_share
        detector.load(combined)
    return detector
