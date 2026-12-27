import numpy as np

from tests.support.federations import flows_of, shorten_training, small_federation
from tests.support.workspace import change_study
from tomotax.baselines.fedmt import match_labels, train_fedmt
from tomotax.types import Seed

THEIRS = [0, 1, 2] * 40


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


def test_abstaining_clients_only_receive_weights() -> None:
    shorten_training(rounds=2)
    change_study("fedmt", "confident_probability", value=0.9999999)
    federation = small_federation()
    result = train_fedmt(federation, Seed(0))
    assert result.transfers == 2 * len(federation.peers)


def test_confident_clients_return_one_update_each_round() -> None:
    shorten_training(rounds=2)
    change_study("fedmt", "confident_probability", value=0.3)
    federation = small_federation()
    result = train_fedmt(federation, Seed(0))
    assert result.transfers == 4 * len(federation.peers)


def test_fedmt_learns_the_recipient_classes_from_coarser_peers() -> None:
    shorten_training(rounds=6)
    asked = [0, 1, 2] * 5
    found = train_fedmt(small_federation(), Seed(0)).detector.predict(flows_of(asked, 8))
    np.testing.assert_array_equal(found.argmax(axis=1), asked)
