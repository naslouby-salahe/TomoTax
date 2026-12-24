import numpy as np

from tomotax.learning.network import train_compact_network
from tomotax.learning.trees import LabeledFlows
from tomotax.types import ClassCount, Seed


def _clusters() -> LabeledFlows:
    labels = np.repeat(np.arange(3), 20)
    noise = np.random.default_rng(0).normal(0, 0.3, (60, 3))
    flows = (np.eye(3)[labels] * 3 + noise).astype(np.float32)
    return LabeledFlows(flows, labels, np.ones(60), ClassCount(3))


def test_the_network_learns_and_repeats_exactly() -> None:
    training = _clusters()
    first, second = (
        train_compact_network(training, Seed(1)).predict(training.flows) for _ in range(2)
    )
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first.sum(axis=1), 1)
    np.testing.assert_array_equal(first.argmax(axis=1), training.classes)


def test_another_seed_gives_another_network() -> None:
    training = _clusters()
    first, second = (
        train_compact_network(training, Seed(seed)).predict(training.flows) for seed in range(2)
    )
    assert not np.array_equal(first, second)
