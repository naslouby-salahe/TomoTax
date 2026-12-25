from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tomotax.config import study_config
from tomotax.datasets.sites import Federation, HiddenLabels
from tomotax.learning.detector import Detector, Schedule, new_detector, train_detector
from tomotax.learning.trees import LabeledFlows, TreeModel, balanced_weights, train_trees
from tomotax.runtime.accelerator import training_device
from tomotax.runtime.logs import step
from tomotax.types import ClassCount, FeatureCount, Seed, Share, TreeRole

if TYPE_CHECKING:
    from torch import Tensor


@step
def train_centralized_network(federation: Federation, hidden: HiddenLabels, seed: Seed) -> Detector:
    import torch
    from torch.nn import functional

    _ = torch.default_generator.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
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
