import numpy as np

from tomotax.learning.probe import (
    EmbeddedLabels,
    fit_probe,
    fit_temperature,
    held_out_similarities,
    to_probabilities,
)
from tomotax.types import ClassCount


def _labeled(spread: float = 0.1) -> EmbeddedLabels:
    classes = np.repeat(np.arange(3), 6)
    raw = np.eye(3)[classes] + np.random.default_rng(0).normal(0, spread, (18, 3))
    unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    return EmbeddedLabels(unit, classes, ClassCount(3))


def test_the_probe_separates_clear_classes() -> None:
    labeled = _labeled()
    found = fit_probe(labeled).predict(labeled.embeddings)
    np.testing.assert_allclose(found.sum(axis=1), 1)
    np.testing.assert_array_equal(found.argmax(axis=1), labeled.classes)


def test_a_flow_is_compared_with_a_centre_that_leaves_it_out() -> None:
    labeled = _labeled(0.5)
    rest = labeled.embeddings[1:6].sum(axis=0, keepdims=True)
    expected = labeled.embeddings[:1] @ rest.T / np.linalg.norm(rest)
    np.testing.assert_allclose(held_out_similarities(labeled)[:1, :1], expected)


def test_the_temperature_softens_wrong_confident_scores() -> None:
    scores = np.tile([4.0, 0.0], (4, 1))
    found = fit_temperature(scores, np.array([0, 0, 0, 1]))
    np.testing.assert_allclose(to_probabilities(scores / found), [[0.75, 0.25]] * 4, atol=1e-3)
