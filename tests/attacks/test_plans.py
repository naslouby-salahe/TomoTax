from dataclasses import replace

import numpy as np
import pytest

from tests.support.federations import small_draw
from tomotax.attacks.plans import AttackPlan, Insider
from tomotax.types import Attack, SiteCount, SiteIndex


def _plan(kind: Attack, dishonest: int = 1) -> AttackPlan:
    return AttackPlan(kind=kind, dishonest=SiteCount(dishonest))


def test_the_first_peer_is_honest_and_the_next_ones_are_not() -> None:
    plan = _plan(Attack.RANDOM_LABELS, 2)
    assert [plan.is_dishonest(SiteIndex(site)) for site in range(4)] == [False, True, True, False]


def test_only_dishonest_peers_reverse_their_updates() -> None:
    plan = _plan(Attack.REVERSED_UPDATES)
    assert [plan.update_factor(SiteIndex(site)) for site in range(3)] == [1, -5, 1]
    assert _plan(Attack.RANDOM_LABELS).update_factor(SiteIndex(1)) == 1


def test_one_peer_cannot_collude() -> None:
    assert not _plan(Attack.COLLUDING_PEERS).has_enough_peers()
    assert _plan(Attack.COLLUDING_PEERS, 2).has_enough_peers()
    assert _plan(Attack.ADAPTIVE_PEER).has_enough_peers()


@pytest.mark.parametrize("kind", Attack)
def test_a_plan_is_described_in_words(kind: Attack) -> None:
    assert "_" not in _plan(kind).describe()


def test_an_insider_knows_which_groups_hold_benign_and_critical_flows() -> None:
    insider = Insider.at(small_draw(), SiteIndex(1))
    assert insider.benign_group() == 0
    assert insider.critical_groups().tolist() == [False, True]
    np.testing.assert_array_equal(insider.critical_flows(), np.equal(insider.classes, 2))


def test_the_benign_group_is_never_a_critical_group() -> None:
    insider = replace(Insider.at(small_draw(), SiteIndex(1)), label_map=np.eye(2)[[0, 1, 0]])
    assert not insider.critical_groups().any()
