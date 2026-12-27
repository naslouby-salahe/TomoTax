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
    ItemCount,
    LabelMap,
    Probabilities,
    RowIndices,
    Seed,
    Share,
)

if TYPE_CHECKING:
    from torch import Tensor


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

    _ = torch.default_generator.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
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
