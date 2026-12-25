import math

import numpy as np
import pytest

from tests.support.federations import flows_of
from tomotax.learning.local_prior import (
    OwnLabels,
    fit_own_models,
    held_out_opinions,
    local_prior,
    log_loss,
    mix_in_logs,
)
from tomotax.learning.probe import EmbeddedLabels, FlowEvidence, OwnOpinions, SharedEvidence
from tomotax.types import ClassCount, Kibibytes, Seed, Share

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
