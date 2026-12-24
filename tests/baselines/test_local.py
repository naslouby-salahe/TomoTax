from collections.abc import Callable

import numpy as np
import pytest

from tomotax.baselines.local import train_local_network, train_local_trees
from tomotax.datasets.sites import RecipientSite
from tomotax.learning.network import NetworkModel
from tomotax.learning.trees import TreeModel
from tomotax.types import ClassCount, Seed


@pytest.mark.parametrize("train", [train_local_network, train_local_trees])
def test_only_the_labeled_flows_are_used(
    train: Callable[[RecipientSite, ClassCount, Seed], NetworkModel | TreeModel],
) -> None:
    labels = np.repeat(np.arange(2), 20)
    labeled = np.repeat(labels[:, None], 3, axis=1).astype(np.float32)
    first, second = (
        train(RecipientSite(labeled, labels, unlabeled), ClassCount(2), Seed(0)).predict(labeled)
        for unlabeled in (np.zeros((5, 3), np.float32), np.ones((9, 3), np.float32))
    )
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first.argmax(axis=1), labels)
