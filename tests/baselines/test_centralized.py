import numpy as np

from tests.support.federations import flows_of, shorten_training, small_federation
from tomotax.baselines.centralized import train_centralized_network, train_centralized_trees
from tomotax.datasets.sites import HiddenLabels
from tomotax.types import Seed

THEIRS = np.array([0, 1, 2] * 40)


def test_the_centralized_network_learns_from_the_true_classes_of_the_peers() -> None:
    shorten_training()
    federation = small_federation()
    renamed = np.array([0, 2, 1])[THEIRS]
    asked = flows_of([0, 1, 2] * 5, 8)
    for classes, expected in ((THEIRS, [0, 1, 2]), (renamed, [0, 2, 1])):
        hidden = HiddenLabels((), (classes, classes), THEIRS)
        found = train_centralized_network(federation, hidden, Seed(0)).predict(asked)
        np.testing.assert_array_equal(found.argmax(axis=1), expected * 5)


def test_centralized_trees_learn_from_the_true_classes_of_the_peers() -> None:
    shorten_training()
    federation = small_federation()
    asked = flows_of([0, 1, 2] * 5, 8)
    hidden = HiddenLabels((), (THEIRS, THEIRS), THEIRS)
    found = train_centralized_trees(federation, hidden, Seed(0)).predict(asked)
    np.testing.assert_array_equal(found.argmax(axis=1), [0, 1, 2] * 5)
