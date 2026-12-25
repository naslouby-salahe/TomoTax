import numpy as np

from tomotax.learning.trees import LabeledFlows, balanced_weights, train_trees
from tomotax.types import ClassCount, Seed, TreeRole


def _separable(per_class: int, classes: int = 3) -> LabeledFlows:
    generator = np.random.default_rng(0)
    labels = np.repeat(np.arange(2), per_class)
    flows = generator.normal(labels[:, None] * 4, 1, (len(labels), 4)).astype(np.float32)
    return LabeledFlows(flows, labels, np.ones(len(labels)), ClassCount(classes))


def test_trees_separate_classes_and_repeat_exactly() -> None:
    training = _separable(30)
    first, second = (
        train_trees(TreeRole.LOCAL, training, Seed(3)).predict(training.flows) for _ in range(2)
    )
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first.sum(axis=1), 1)
    assert np.mean(np.equal(first.argmax(axis=1), training.classes)) > 0.95


def test_a_class_without_flows_keeps_its_column_and_is_never_predicted() -> None:
    training = _separable(30)
    found = train_trees(TreeRole.LOCAL, training, Seed(0)).predict(training.flows)
    assert found.shape == (60, 3)
    assert found[:, 2].max() < 0.01


def test_very_few_labels_still_allow_splits() -> None:
    training = _separable(3, classes=2)
    found = train_trees(TreeRole.LOCAL, training, Seed(0)).predict(training.flows)
    assert np.ptp(found[:, 0]) > 0.1


def test_every_present_class_gets_the_same_total_weight() -> None:
    classes = np.array([0, 0, 0, 2])
    weights = balanced_weights(classes)
    np.testing.assert_allclose(np.bincount(classes, weights=weights), [2, 0, 2])


def test_the_size_of_a_model_is_measured() -> None:
    assert train_trees(TreeRole.LOCAL, _separable(30), Seed(0)).size() > 1
