import numpy as np

from tomotax.baselines.local import train_local_trees
from tomotax.datasets.sites import RecipientSite
from tomotax.types import ClassCount, Seed


def test_only_the_labeled_flows_are_used() -> None:
    labels = np.repeat(np.arange(2), 20)
    labeled = np.repeat(labels[:, None], 3, axis=1).astype(np.float32)
    first, second = (
        train_local_trees(RecipientSite(labeled, labels, unlabeled), ClassCount(2), Seed(0))
        for unlabeled in (np.zeros((5, 3), np.float32), np.ones((9, 3), np.float32))
    )
    np.testing.assert_array_equal(first.predict(labeled), second.predict(labeled))
    np.testing.assert_array_equal(first.predict(labeled).argmax(axis=1), labels)
