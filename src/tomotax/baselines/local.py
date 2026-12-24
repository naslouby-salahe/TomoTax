import numpy as np

from tomotax.datasets.sites import RecipientSite
from tomotax.learning.trees import LabeledFlows, TreeModel, train_trees
from tomotax.types import ClassCount, Seed, TreeRole


def train_local_trees(recipient: RecipientSite, classes: ClassCount, seed: Seed) -> TreeModel:
    training = LabeledFlows(
        flows=recipient.labeled,
        classes=recipient.classes,
        weights=np.ones(len(recipient.classes)),
        class_count=classes,
    )
    return train_trees(TreeRole.LOCAL, training, seed)
