import math

import numpy as np

from tomotax.config import study_config
from tomotax.datasets.sites import RecipientSite
from tomotax.learning.trees import LabeledFlows, TreeModel, train_trees
from tomotax.runtime.logs import step
from tomotax.types import ClassCount, Probabilities, SampleWeights, Seed, TreeRole


def certainty(targets: Probabilities) -> SampleWeights:
    entropy = -np.sum(targets * np.log(np.where(targets > 0, targets, 1)), axis=1)
    lowest = study_config().student.smallest_certainty
    return np.clip(1 - entropy / math.log(len(targets.T)), lowest, 1)


@step
def distill(recipient: RecipientSite, targets: Probabilities, seed: Seed) -> TreeModel:
    settings = study_config().student
    rows, classes = np.nonzero(targets > settings.smallest_target)
    soft = certainty(targets)[rows] * targets[rows, classes]
    flows = len(recipient.unlabeled) + len(recipient.labeled)
    labeled = np.full(len(recipient.labeled), settings.labeled_share / len(recipient.labeled))
    weights = np.concatenate([soft * (1 - settings.labeled_share) / soft.sum(), labeled]) * flows
    training = LabeledFlows(
        flows=np.concatenate([recipient.unlabeled[rows], recipient.labeled]),
        classes=np.concatenate([classes, recipient.classes]),
        weights=weights,
        class_count=ClassCount(len(targets.T)),
    )
    return train_trees(TreeRole.STUDENT, training, seed)
