import numpy as np

from tomotax.datasets.sites import RecipientSite
from tomotax.learning.network import NetworkModel, train_compact_network
from tomotax.learning.trees import LabeledFlows, TreeModel, train_trees
from tomotax.types import ClassCount, Seed, TreeRole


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
