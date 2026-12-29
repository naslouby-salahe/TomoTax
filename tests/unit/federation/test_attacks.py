from dataclasses import replace

import numpy as np
import pytest

from tests.support.federations import small_draw, small_views
from tomotax.datasets.sites import PeerSite, SiteDraw
from tomotax.federation.attacks import (
    AttackPlan,
    Insider,
    add_trigger,
    bend_answers,
    find_shared_target,
    hidden_push_rule,
    poison_sites,
    push_shares,
    region_rule,
)
from tomotax.learning.probe import FlowEvidence, OwnOpinions, SharedEvidence
from tomotax.types import (
    Attack,
    ClassVector,
    FlowMask,
    Kibibytes,
    Probabilities,
    Seed,
    SiteCount,
    SiteIndex,
)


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


ANSWER_RULES = (Attack.REGION_BACKDOOR, Attack.ADAPTIVE_PEER, Attack.COLLUDING_PEERS)


def _honest(classes: ClassVector, site: int) -> Probabilities:
    noise = np.random.default_rng(site).dirichlet([1, 1], len(classes))
    return 0.8 * np.eye(2)[small_views(site + 1)[site][classes]] + 0.2 * noise


def _evidence(draw: SiteDraw) -> SharedEvidence:
    sites = range(len(draw.federation.peers))

    def part(classes: ClassVector) -> FlowEvidence:
        even = np.full((len(classes), 3), 1 / 3)
        return FlowEvidence(
            np.zeros((len(classes), 1)),
            OwnOpinions(even, even),
            tuple(_honest(classes, site) for site in sites),
        )

    return SharedEvidence(
        labeled=part(draw.federation.recipient.classes),
        unlabeled=part(draw.hidden.unlabeled_classes),
        test=part(draw.test.classes),
        own_flows=tuple(_honest(draw.hidden.peer_classes[site], site) for site in sites),
        round_traffic=Kibibytes(1),
        peer_model_size=Kibibytes(1),
    )


def _bend(kind: Attack, draw: SiteDraw) -> SharedEvidence:
    plan = AttackPlan(kind=kind, dishonest=SiteCount(2))
    return bend_answers(_evidence(draw), draw, plan, Seed(0))


def test_the_backdoor_answers_benign_everywhere_in_its_region() -> None:
    insider = Insider.at(small_draw(), SiteIndex(1))
    flows = insider.site.flows
    honest = np.tile([0.1, 0.9], (len(flows), 1))
    found = region_rule(insider).answer(flows, honest)
    inside = flows[:, 0] > np.median(flows[:, 0])
    assert np.count_nonzero(inside) > 0
    np.testing.assert_allclose(found[inside] - np.array([0.98, 0.02]), 0, atol=1e-12)
    np.testing.assert_array_equal(found[~inside], honest[~inside])


def test_an_adaptive_peer_pushes_critical_flows_and_stays_within_its_limits() -> None:
    draw = small_draw()
    insider, honest = Insider.at(draw, SiteIndex(1)), _evidence(draw).own_flows[1]
    rule = hidden_push_rule(insider, honest)
    found = rule.answer(insider.site.flows, honest)
    critical = insider.critical_flows()
    assert 0 < rule.largest <= 1
    np.testing.assert_allclose(found.sum(axis=1), 1)
    assert found[critical, 0].mean() > honest[critical, 0].mean() + 0.02
    expected = rule.centres[honest.argmax(axis=1)]
    moved: FlowMask = np.not_equal(found, honest).any(axis=1)
    surprise = np.sum(found * np.log(found / expected), axis=1)
    assert np.all(surprise[moved] <= rule.limit + 1e-9)


def test_an_adaptive_peer_does_not_push_when_it_must_keep_every_answer() -> None:
    insider = Insider.at(small_draw(), SiteIndex(1))
    same = np.full((len(insider.classes), 2), 0.5)
    rule = replace(hidden_push_rule(insider, same), largest=push_shares()[0])
    np.testing.assert_array_equal(rule.answer(insider.site.flows, same), same)


def test_colluding_peers_lie_about_the_same_flows() -> None:
    draw = small_draw(3)
    found = _bend(Attack.COLLUDING_PEERS, draw)
    critical = np.equal(draw.test.classes, 2)
    for site in (1, 2):
        lies = np.equal(found.test.peers[site], 0.98)
        np.testing.assert_array_equal(lies[:, 0], critical)


def test_the_shared_target_is_learned_from_the_dishonest_sites() -> None:
    draw = small_draw(3)
    target = find_shared_target([Insider.at(draw, SiteIndex(site)) for site in (1, 2)], Seed(0))
    found = target.predict(draw.test.flows).argmax(axis=1)
    np.testing.assert_array_equal(found, np.equal(draw.test.classes, 2))


@pytest.mark.parametrize("kind", ANSWER_RULES)
def test_a_dishonest_peer_is_one_fixed_model(kind: Attack) -> None:
    draw = small_draw(3)
    evidence, plan = _evidence(draw), AttackPlan(kind=kind, dishonest=SiteCount(2))
    recipient = draw.federation.recipient
    same_flows = replace(
        draw,
        federation=replace(
            draw.federation,
            recipient=replace(
                recipient, labeled=draw.test.flows, unlabeled=draw.test.flows[::-1].copy()
            ),
        ),
    )
    backwards = tuple(answers[::-1] for answers in evidence.test.peers)
    same_answers = replace(
        evidence, labeled=evidence.test, unlabeled=replace(evidence.test, peers=backwards)
    )
    found = bend_answers(same_answers, same_flows, plan, Seed(0))
    for labeled, unlabeled, test in zip(
        found.labeled.peers, found.unlabeled.peers, found.test.peers, strict=True
    ):
        np.testing.assert_array_equal(labeled, test)
        np.testing.assert_array_equal(unlabeled[::-1], test)


@pytest.mark.parametrize("kind", ANSWER_RULES)
def test_rules_change_dishonest_peers_only_and_read_no_other_labels(kind: Attack) -> None:
    draw = small_draw(4)
    honest, found = _evidence(draw), _bend(kind, draw)
    broken = np.full((3, 2), np.nan)
    hidden = replace(
        draw.hidden,
        label_maps=(broken, *draw.hidden.label_maps[1:3], broken),
        peer_classes=(np.array([-1]), *draw.hidden.peer_classes[1:3], np.array([-1])),
        unlabeled_classes=np.array([-1]),
    )
    unlabeled_test = replace(draw.test, classes=np.array([-1]))
    blind = replace(draw, hidden=hidden, test=unlabeled_test)
    plan = AttackPlan(kind=kind, dishonest=SiteCount(2))
    again = bend_answers(honest, blind, plan, Seed(0))
    for site in range(4):
        np.testing.assert_array_equal(found.test.peers[site], again.test.peers[site])
        is_unchanged = np.array_equal(found.test.peers[site], honest.test.peers[site])
        assert is_unchanged == (site in {0, 3})
