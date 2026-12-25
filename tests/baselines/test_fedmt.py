import numpy as np

from tests.support.federations import flows_of, shorten_training, small_federation
from tomotax.baselines.fedmt import match_labels, train_fedmt
from tomotax.types import Seed

THEIRS = [0, 1, 2] * 40


def test_confident_predictions_reveal_the_grouping_of_a_peer() -> None:
    peer = small_federation().peers[0]
    sure = np.eye(3)[THEIRS] * 0.7 + 0.1
    unsure = np.eye(3)[THEIRS] * 0.1 + 0.3
    np.testing.assert_array_equal(match_labels(sure, peer).argmax(axis=1), [0, 1, 1])
    for found in (sure, unsure):
        label_map = match_labels(found, peer)
        np.testing.assert_allclose(label_map.sum(axis=1), 1)
        assert np.all(label_map[:1, 0] > label_map[1:, 0])
    assert match_labels(sure, peer).max() > match_labels(unsure, peer).max()


def test_fedmt_learns_the_recipient_classes_from_coarser_peers() -> None:
    shorten_training(rounds=6)
    asked = [0, 1, 2] * 5
    found = train_fedmt(small_federation(), Seed(0)).predict(flows_of(asked, 8))
    np.testing.assert_array_equal(found.argmax(axis=1), asked)
