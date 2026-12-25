import math

import numpy as np
import pytest

from tests.support.federations import flows_of
from tomotax.learning.local_prior import OwnLabels, fit_local_prior, log_loss, mix_in_logs
from tomotax.learning.probe import EmbeddedLabels
from tomotax.types import ClassCount, Seed, Share

CLASSES = [0, 1, 2] * 8


def _labels(*, informative_flows: bool) -> OwnLabels:
    clear, random = flows_of(CLASSES, 0), flows_of([0] * len(CLASSES), 1)
    flows, vectors = (clear, random) if informative_flows else (random, clear)
    unit = vectors.astype(np.float64) / np.linalg.norm(vectors, axis=1, keepdims=True)
    return OwnLabels(flows, EmbeddedLabels(unit, np.array(CLASSES), ClassCount(3)))


@pytest.mark.parametrize("informative_flows", [True, False])
def test_the_prior_relies_on_whichever_model_works(*, informative_flows: bool) -> None:
    labels = _labels(informative_flows=informative_flows)
    prior = fit_local_prior(labels, Seed(0))
    assert (prior.tree_share >= 0.5) is informative_flows
    found = prior.predict(labels.flows, labels.embedded.embeddings)
    np.testing.assert_allclose(found.sum(axis=1), 1)
    np.testing.assert_array_equal(found.argmax(axis=1), CLASSES)


def test_the_share_moves_between_both_models() -> None:
    probed, grown = np.array([[0.9, 0.1]]), np.array([[0.1, 0.9]])
    np.testing.assert_allclose(mix_in_logs(probed, grown, Share(0)), probed)
    np.testing.assert_allclose(mix_in_logs(probed, grown, Share(1)), grown)
    np.testing.assert_allclose(mix_in_logs(probed, grown, Share(0.5)), [[0.5, 0.5]])


def test_the_loss_of_an_impossible_class_is_limited() -> None:
    assert log_loss(np.eye(2), np.array([0, 1])) == 0
    assert log_loss(np.eye(2), np.array([1, 0])) == pytest.approx(-math.log(1e-6))
