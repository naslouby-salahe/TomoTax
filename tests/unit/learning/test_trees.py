import numpy as np

from tomotax.learning.trees import LabeledFlows, SoftLabeledFlows, balanced_weights, train_trees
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


def test_soft_gradient_matches_expanded_cross_entropy() -> None:
    from lightgbm import Dataset

    features = np.zeros((2, 1), dtype=np.float32)
    weights = np.array([0.3, 1.7])
    targets = np.array([[0.981, 0.018, 0.001], [0.1, 0.35, 0.55]])
    training = SoftLabeledFlows(features, targets, weights)
    rows = Dataset(features, label=targets.argmax(axis=1))
    scores = np.array([[0.5, -0.5, 0.1], [-3.1, 2.1, 1.5]])
    gradient, curvature = training.derivatives(scores, rows)
    exp = np.exp(scores)
    p = exp / exp.sum(axis=1, keepdims=True)
    expanded = np.sum(targets[:, :, None] * (p[:, None, :] - np.eye(3)), axis=1)
    np.testing.assert_allclose(gradient, weights[:, None] * expanded)
    np.testing.assert_allclose(curvature, weights[:, None] * 1.5 * p * (1 - p))
    extreme, scale = training.derivatives(scores * 1000, rows)
    assert np.all(np.isfinite(extreme))
    assert np.all(scale >= 0)
