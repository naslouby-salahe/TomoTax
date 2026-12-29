import math
from collections.abc import Callable

import numpy as np
import pytest

from tests.support.federations import flows_of, shorten_training, small_federation
from tests.support.peers import FIRST_SPLIT, SECOND_SPLIT, view_of
from tests.support.workspace import change_study
from tomotax.datasets.sites import HiddenLabels, RecipientSite
from tomotax.federation.baselines import (
    fit_stacker,
    match_labels,
    multiply_experts,
    stacked_features,
    train_centralized_network,
    train_centralized_trees,
    train_fedmt,
    train_local_network,
    train_local_trees,
)
from tomotax.learning.networks import NetworkModel
from tomotax.learning.probe import FlowEvidence, LabeledEvidence, OwnOpinions
from tomotax.learning.trees import TreeModel
from tomotax.types import ClassCount, PriorWeight, Seed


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


def test_confident_predictions_reveal_the_grouping_of_a_peer() -> None:
    peer = small_federation().peers[0]
    sure = np.eye(3)[THEIRS] * 0.7 + 0.1
    unsure = np.eye(3)[THEIRS] * 0.1 + 0.3
    matched = match_labels(sure, peer)
    assert matched is not None
    np.testing.assert_array_equal(matched.mapping.argmax(axis=1), [0, 1, 1])
    np.testing.assert_allclose(matched.mapping.sum(axis=1), 1)
    assert match_labels(unsure, peer) is None


def test_single_confident_row_excludes_boundary_and_uncertain_rows() -> None:
    peer = small_federation().peers[0]
    change_study("fedmt", "confident_probability", value=0.6)
    found = np.tile([0.6, 0.2, 0.2], (len(peer.groups), 1))
    found[0] = [0.9, 0.05, 0.05]
    matched = match_labels(found, peer)
    assert matched is not None
    np.testing.assert_array_equal(matched.rows, [0])
    assert matched.mapping[0, 0] > 0.98
    np.testing.assert_allclose(matched.mapping[1:], 0.5)


@pytest.mark.parametrize(("threshold", "transfers"), [(0.9999999, 2), (0.3, 4)])
def test_only_participating_clients_upload_weights(threshold: float, transfers: int) -> None:
    shorten_training(rounds=2)
    change_study("fedmt", "confident_probability", value=threshold)
    federation = small_federation()
    result = train_fedmt(federation, Seed(0))
    assert result.transfers == transfers * len(federation.peers)


def test_fedmt_learns_the_recipient_classes_from_coarser_peers() -> None:
    shorten_training(rounds=6)
    asked = [0, 1, 2] * 5
    found = train_fedmt(small_federation(), Seed(0)).detector.predict(flows_of(asked, 8))
    np.testing.assert_array_equal(found.argmax(axis=1), asked)


def _evidence(classes: list[int], sharpness: float) -> FlowEvidence:
    views = (
        np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
        np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
    )
    noise = np.random.default_rng(len(classes)).normal(0, 1, (len(classes), 4))
    return FlowEvidence(
        embeddings=noise / np.linalg.norm(noise, axis=1, keepdims=True),
        own=OwnOpinions(np.eye(3)[classes], np.eye(3)[classes]),
        peers=tuple(view[classes] * sharpness + (1 - sharpness) / 2 for view in views),
    )


def test_two_coarse_peers_together_identify_three_classes() -> None:
    known, asked = [0, 1, 2] * 6, [2, 1, 0, 0]
    labeled = LabeledEvidence(_evidence(known, 0.95), np.array(known), ClassCount(3))
    found = fit_stacker(labeled)(_evidence(asked, 0.95))
    np.testing.assert_allclose(found.sum(axis=1), 1)
    np.testing.assert_array_equal(found.argmax(axis=1), asked)


def test_a_probability_of_zero_stays_finite() -> None:
    features = stacked_features(_evidence([0, 1], 1))
    assert features.shape == (2, 8)
    assert np.isfinite(features).all()
    np.testing.assert_allclose(np.sort(features, axis=1)[:, :2], math.log(1e-4))


def test_experts_add_their_evidence_to_the_prior() -> None:
    truth, even = np.eye(3), np.full((3, 3), 1 / 3)
    views = (view_of(truth, FIRST_SPLIT), view_of(truth, SECOND_SPLIT))
    found = multiply_experts(even, views, PriorWeight(1))
    np.testing.assert_allclose(found.sum(axis=1), 1)
    np.testing.assert_array_equal(found.argmax(axis=1), [0, 1, 2])


def test_a_heavier_prior_counts_more() -> None:
    prior = np.array([[0.6, 0.2, 0.2]])
    views = (view_of(np.array([[0.0, 0.5, 0.5]]), FIRST_SPLIT),)
    light, heavy = (multiply_experts(prior, views, PriorWeight(item)) for item in (0.1, 10))
    assert light[0, 0] < prior[0, 0] < heavy[0, 0]
