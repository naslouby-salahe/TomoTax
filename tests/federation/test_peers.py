import numpy as np
import pytest

from tests.support.federations import flows_of, shorten_training, small_federation
from tomotax.datasets.sites import HeldOutFlows, HiddenLabels, SiteDraw
from tomotax.federation.peers import blend, gather_evidence, train_peer_trees
from tomotax.types import Seed, Share


def test_peers_learn_their_own_groups() -> None:
    peer = small_federation().peers[0]
    found = train_peer_trees(peer, Seed(0)).predict(peer.flows)
    assert np.mean(np.equal(found.argmax(axis=1), peer.groups)) > 0.95


def test_a_blend_mixes_both_models_and_stays_a_distribution() -> None:
    heads, trees = np.array([[0.8, 0.2]]), np.array([[0.2, 0.8]])
    np.testing.assert_allclose(blend(heads, trees, Share(0.5)), [[0.5, 0.5]])
    np.testing.assert_allclose(blend(heads, trees, Share(0)), heads)
    np.testing.assert_allclose(blend(heads, trees, Share(1)), trees)


def test_evidence_covers_every_flow_set_without_reading_hidden_labels() -> None:
    shorten_training()
    federation = small_federation()
    test = HeldOutFlows(flows_of([0, 1, 2], 9), np.array([0, 1, 2]))
    empty = np.array([], dtype=np.int64)
    draw = SiteDraw(federation, test, HiddenLabels((), (), empty))
    evidence = gather_evidence(draw, Seed(0))
    for found, count in ((evidence.labeled, 15), (evidence.unlabeled, 120), (evidence.test, 3)):
        assert found.embeddings.shape == (count, 8)
        assert [scores.shape for scores in found.peers] == [(count, 2)] * 2
        for scores in found.peers:
            np.testing.assert_allclose(scores.sum(axis=1), 1)
    assert evidence.round_traffic > 0
    assert evidence.peer_model_size > 0
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(evidence.test.peers[0], evidence.test.peers[1])
