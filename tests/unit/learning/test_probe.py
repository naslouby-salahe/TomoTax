import math

import numpy as np
import pytest

from tests.support.federations import flows_of
from tomotax.learning.probe import (
    EmbeddedLabels,
    FlowEvidence,
    OwnLabels,
    OwnOpinions,
    SharedEvidence,
    fit_own_models,
    fit_probe,
    fit_temperature,
    held_out_opinions,
    held_out_similarities,
    local_prior,
    log_loss,
    mix_in_logs,
)
from tomotax.learning.trees import to_probabilities
from tomotax.types import ClassCount, Kibibytes, Seed, Share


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


CLASSES = np.array([0, 1, 2] * 8)
CLEAR = np.eye(3)[CLASSES] * 0.7 + 0.1
SHARES = (Share(0), Share(0.5), Share(1))
EVEN = np.full((24, 3), 1 / 3)


@pytest.mark.parametrize("opinions", [OwnOpinions(CLEAR, EVEN), OwnOpinions(EVEN, CLEAR)])
def test_the_prior_relies_on_whichever_model_works(opinions: OwnOpinions) -> None:
    flows = FlowEvidence(np.zeros((24, 1)), opinions, ())
    prior = local_prior(
        SharedEvidence(flows, flows, flows, (), Kibibytes(0), Kibibytes(0)), CLASSES, SHARES
    )
    for found in (prior.labeled, prior.unlabeled, prior.test):
        np.testing.assert_allclose(found, CLEAR)


def test_opinions_on_labeled_flows_come_from_models_that_did_not_see_them() -> None:
    flows = flows_of([0] * len(CLASSES), 1)
    unit = flows.astype(np.float64) / np.linalg.norm(flows, axis=1, keepdims=True)
    labels = OwnLabels(flows, EmbeddedLabels(unit, CLASSES, ClassCount(3)))
    seen = fit_own_models(labels, Seed(0)).predict(flows, unit)
    unseen = held_out_opinions(labels, Seed(0))
    assert np.mean(np.equal(seen.grown.argmax(axis=1), CLASSES)) > 0.8
    assert np.mean(np.equal(unseen.grown.argmax(axis=1), CLASSES)) < 0.7
    np.testing.assert_allclose(unseen.probed.sum(axis=1), 1)


def test_the_share_moves_between_both_models() -> None:
    opinions = OwnOpinions(np.array([[0.9, 0.1]]), np.array([[0.1, 0.9]]))
    np.testing.assert_allclose(mix_in_logs(opinions, Share(0)), opinions.probed)
    np.testing.assert_allclose(mix_in_logs(opinions, Share(1)), opinions.grown)
    np.testing.assert_allclose(mix_in_logs(opinions, Share(0.5)), [[0.5, 0.5]])


def test_the_loss_of_an_impossible_class_is_limited() -> None:
    assert log_loss(np.eye(2), np.array([0, 1])) == 0
    assert log_loss(np.eye(2), np.array([1, 0])) == pytest.approx(-math.log(1e-6))
