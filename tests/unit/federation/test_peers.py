import numpy as np
import pytest

from tests.support.federations import (
    NO_CATEGORIES,
    flows_of,
    shorten_training,
    small_draw,
    small_federation,
)
from tests.support.outcomes import SAMPLE
from tomotax.datasets.sites import HeldOutFlows, HiddenLabels, SiteDraw
from tomotax.federation.attacks import AttackPlan, poison_sites
from tomotax.federation.peers import blend, blend_evidence, gather_evidence, train_peer_trees
from tomotax.federation.recipient import FusionTask, weigh_peers
from tomotax.learning.probe import LocalPrior
from tomotax.types import Attack, ClassCount, FlowCount, Kibibytes, Seed, Share, SiteCount
from tomotax.types import TestExclusions as ExclusionCounts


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
    draw = SiteDraw(
        SAMPLE,
        federation,
        test,
        HiddenLabels((), (), empty),
        Kibibytes(0),
        NO_CATEGORIES,
        np.arange(len(test.classes)),
        ExclusionCounts(training_overlap=FlowCount(0), repeated_input_class=FlowCount(0)),
    )
    evidence = blend_evidence(gather_evidence(draw, Seed(0), None), Share(0.5))
    for found, count in ((evidence.labeled, 15), (evidence.unlabeled, 120), (evidence.test, 3)):
        assert found.embeddings.shape == (count, 8)
        assert [scores.shape for scores in found.peers] == [(count, 2)] * 2
        for scores in found.peers:
            np.testing.assert_allclose(scores.sum(axis=1), 1)
    assert evidence.round_traffic > 0
    assert evidence.peer_model_size > 0
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(evidence.test.peers[0], evidence.test.peers[1])


def test_a_peer_with_random_labels_gets_a_low_informative_weight() -> None:
    shorten_training()
    draw = small_draw(3, copies=1000)
    plan = AttackPlan(kind=Attack.RANDOM_LABELS, dishonest=SiteCount(1))
    gathered = gather_evidence(poison_sites(draw, plan, Seed(0)), Seed(0), plan)
    evidence = blend_evidence(gathered, Share(0.5))
    prior = LocalPrior(*(part.own.grown for part in (evidence.labeled,) * 3))
    classes = draw.federation.recipient.classes
    weights = weigh_peers(FusionTask(evidence, prior, classes, ClassCount(3), None))
    np.testing.assert_array_equal(weights > 0.4, [True, False, True])


def test_evidence_includes_the_answers_of_each_peer_on_its_own_flows() -> None:
    shorten_training()
    draw = small_draw()
    evidence = blend_evidence(gather_evidence(draw, Seed(0)), Share(0.5))
    for answers, peer in zip(evidence.own_flows, draw.federation.peers, strict=True):
        assert np.mean(np.equal(answers.argmax(axis=1), peer.groups)) > 0.95
