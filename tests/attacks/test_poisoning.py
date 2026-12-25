from dataclasses import replace

import numpy as np
import pytest

from tests.support.federations import small_draw
from tomotax.attacks.plans import AttackPlan
from tomotax.attacks.poisoning import add_trigger, poison_sites
from tomotax.datasets.sites import PeerSite, SiteDraw
from tomotax.types import Attack, FlowMask, Seed, SiteCount

CRITICAL: FlowMask = np.array([False, False, True] * 40)


def _poison(kind: Attack, draw: SiteDraw, seed: int = 0) -> SiteDraw:
    return poison_sites(draw, AttackPlan(kind=kind, dishonest=SiteCount(1)), Seed(seed))


def _dishonest(kind: Attack, seed: int = 0) -> PeerSite:
    return _poison(kind, small_draw(), seed).federation.peers[1]


def test_random_labels_say_nothing_about_the_flows() -> None:
    honest, found = small_draw().federation.peers[1], _dishonest(Attack.RANDOM_LABELS)
    np.testing.assert_array_equal(found.flows, honest.flows)
    assert set(found.groups) == {0, 1}
    assert 0.35 < np.mean(np.equal(found.groups, honest.groups)) < 0.65


def test_renamed_labels_move_every_group_to_another_name() -> None:
    honest, found = small_draw().federation.peers[1], _dishonest(Attack.RENAMED_LABELS)
    np.testing.assert_array_equal(found.groups, 1 - honest.groups)


def test_targeted_relabeling_hides_critical_flows_only() -> None:
    honest, found = small_draw().federation.peers[1], _dishonest(Attack.TARGETED_RELABELING)
    assert not found.groups[CRITICAL].any()
    np.testing.assert_array_equal(found.groups[~CRITICAL], honest.groups[~CRITICAL])


def test_the_trigger_changes_the_first_features_of_the_chosen_flows() -> None:
    flows = np.zeros((2, 3), dtype=np.float32)
    marked = add_trigger(flows, np.array([False, True]))
    assert marked.tolist() == [[0, 0, 0], [3, 3, 0]]
    assert not flows.any()


def test_triggered_malware_is_labeled_benign_by_the_dishonest_peer() -> None:
    honest, found = small_draw().federation.peers[1], _dishonest(Attack.TRIGGERED_MALWARE)
    changed: FlowMask = np.not_equal(found.flows, honest.flows).any(axis=1)
    assert 0 < np.count_nonzero(changed) < np.count_nonzero(CRITICAL)
    assert np.all(CRITICAL[changed])
    assert not found.groups[changed].any()
    np.testing.assert_array_equal(found.groups[~changed], honest.groups[~changed])


def test_the_trigger_reaches_only_critical_flows_of_the_recipient() -> None:
    before = small_draw()
    after = _poison(Attack.TRIGGERED_MALWARE, before)
    first, second = before.federation.recipient, after.federation.recipient
    np.testing.assert_array_equal(first.labeled, second.labeled)
    for start, end, classes in (
        (first.unlabeled, second.unlabeled, before.hidden.unlabeled_classes),
        (before.test.flows, after.test.flows, before.test.classes),
    ):
        changed: FlowMask = np.not_equal(start, end)
        critical: FlowMask = np.equal(classes, 2)
        moved = np.count_nonzero(changed.any(axis=1))
        assert 0 < moved < np.count_nonzero(critical)
        assert not np.count_nonzero(changed[~critical])
        assert not np.count_nonzero(changed[:, 2:])
    np.testing.assert_array_equal(before.test.classes, after.test.classes)


@pytest.mark.parametrize("kind", set(Attack) - {Attack.TRIGGERED_MALWARE})
def test_no_other_attack_touches_the_flows_of_the_recipient(kind: Attack) -> None:
    before = small_draw()
    after = _poison(kind, before)
    assert after.federation.recipient is before.federation.recipient
    assert after.test is before.test


@pytest.mark.parametrize("kind", Attack)
def test_an_attack_repeats_for_its_seed_and_reads_no_labels_of_honest_sites(kind: Attack) -> None:
    draw = small_draw(3)
    wrong = replace(
        draw.hidden,
        label_maps=(np.full((3, 2), np.nan), draw.hidden.label_maps[1], np.full((3, 2), np.nan)),
        peer_classes=(np.array([-1]), draw.hidden.peer_classes[1], np.array([-1])),
    )
    first, second = _poison(kind, draw), _poison(kind, replace(draw, hidden=wrong))
    for one, other in zip(first.federation.peers, second.federation.peers, strict=True):
        np.testing.assert_array_equal(one.flows, other.flows)
        np.testing.assert_array_equal(one.groups, other.groups)
    np.testing.assert_array_equal(first.test.flows, second.test.flows)
    for position in (0, 2):
        assert first.federation.peers[position] is draw.federation.peers[position]


def test_another_seed_gives_other_random_labels() -> None:
    first, second = (_dishonest(Attack.RANDOM_LABELS, seed).groups for seed in range(2))
    assert not np.array_equal(first, second)
