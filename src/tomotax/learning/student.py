from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from tomotax.config import study_config
from tomotax.datasets.sites import RecipientSite
from tomotax.learning.detector import Schedule, train_detector
from tomotax.learning.network import NetworkModel, new_compact_network
from tomotax.learning.trees import LabeledFlows, SoftLabeledFlows, TreeModel, train_trees
from tomotax.runtime.accelerator import training_device
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    FeatureCount,
    InvalidValueError,
    Probabilities,
    SampleWeights,
    Seed,
    Share,
    StudentKind,
    TreeRole,
)

if TYPE_CHECKING:
    from torch import Tensor


def certainty(targets: Probabilities) -> SampleWeights:
    entropy = -np.sum(targets * np.log(np.where(targets > 0, targets, 1)), axis=1)
    lowest = study_config().student.smallest_certainty
    return np.clip(1 - entropy / math.log(len(targets.T)), lowest, 1)


def _lesson(recipient: RecipientSite, targets: Probabilities, kind: StudentKind) -> LabeledFlows:
    settings = study_config().student
    known, share = len(recipient.labeled), settings.labeled_share
    if kind is StudentKind.UNLABELED_ONLY:
        known, share = 0, Share(0)
    weighing = np.ones(len(targets)) if kind is StudentKind.EVEN_WEIGHTS else certainty(targets)
    rows, classes = np.nonzero(targets > settings.smallest_target)
    soft = weighing[rows] * targets[rows, classes]
    labeled = np.full(known, share / max(known, 1))
    weights = np.concatenate([soft * (1 - share) / soft.sum(), labeled])
    return LabeledFlows(
        flows=np.concatenate([recipient.unlabeled[rows], recipient.labeled[:known]]),
        classes=np.concatenate([classes, recipient.classes[:known]]),
        weights=weights * (len(recipient.unlabeled) + known),
        class_count=ClassCount(len(targets.T)),
    )


@step
def distill_network(recipient: RecipientSite, targets: Probabilities, seed: Seed) -> NetworkModel:
    import torch
    from torch.nn import functional

    _ = torch.default_generator.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    training = _lesson(recipient, targets, StudentKind.TREES)
    settings, device = study_config().network_student, training_device()
    model = new_compact_network(FeatureCount(len(training.flows.T)), training.class_count)
    classes = torch.as_tensor(training.classes).to(device)
    weights = torch.as_tensor(training.weights).float().to(device)

    def loss(scores: Tensor, rows: Tensor) -> Tensor:
        losses = functional.cross_entropy(scores, classes[rows], reduction="none")
        return (losses * weights[rows]).sum() / weights[rows].sum()

    schedule = Schedule(
        settings.epochs,
        settings.batch_flows,
        settings.learning_rate,
        settings.weight_decay,
        Share(0),
    )
    train_detector(model, torch.as_tensor(training.flows).to(device), loss, schedule)
    return model


def distribution_lesson(recipient: RecipientSite, targets: Probabilities) -> SoftLabeledFlows:
    known, unknown = len(recipient.labeled), len(recipient.unlabeled)
    if not known or not unknown or targets.shape[:-1] != (unknown,):
        raise InvalidValueError("Distillation needs anchors and a target per unlabeled flow")
    if len(targets.T) <= 1 or np.any(targets < 0) or not np.allclose(targets.sum(axis=1), 1):
        raise InvalidValueError("Soft targets must be multiclass probability distributions")
    if np.any(recipient.classes < 0) or np.any(recipient.classes >= len(targets.T)):
        raise InvalidValueError("An anchor class is outside the teacher distribution")
    share = study_config().student.labeled_share
    weights = np.concatenate(
        [np.full(unknown, (1 - share) / unknown), np.full(known, share / known)]
    )
    return SoftLabeledFlows(
        flows=np.concatenate([recipient.unlabeled, recipient.labeled]),
        targets=np.concatenate([targets, np.eye(len(targets.T))[recipient.classes]]),
        weights=weights * (known + unknown),
    )


@step
def distill(
    recipient: RecipientSite, targets: Probabilities, seed: Seed, kind: StudentKind
) -> TreeModel:
    if kind is StudentKind.FULL_DISTRIBUTION:
        return train_trees(TreeRole.STUDENT, distribution_lesson(recipient, targets), seed)
    return train_trees(TreeRole.STUDENT, _lesson(recipient, targets, kind), seed)
