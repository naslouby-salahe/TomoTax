import math

import numpy as np
import pytest

from tests.support.federations import array, shorten_training, small_federation, tensor
from tests.support.workspace import change_study
from tomotax.federation import rounds
from tomotax.federation.attacks import AttackPlan
from tomotax.federation.rounds import (
    RoundUpdates,
    class_margin,
    clip_updates,
    combine_updates,
    head_size,
    round_rate,
    round_traffic,
    train_shared_model,
    trust_change,
)
from tomotax.types import Attack, ClassCount, ItemCount, Margin, Seed, SiteCount, TrainingChange


def test_every_round_sends_the_shared_weights_to_each_peer_and_back() -> None:
    shorten_training(rounds=3)
    assert round_traffic(ItemCount(1000), SiteCount(2)) == 3 * 2 * 2 * 1000 * 4 / 1024


def test_a_head_counts_its_weights_offsets_and_scale() -> None:
    shorten_training()
    model = train_shared_model(small_federation(), Seed(0), None)
    assert head_size(model.peers[0]) == (8 * 2 + 2 + 1) * 4 / 1024


def test_the_same_seed_gives_the_same_model() -> None:
    shorten_training()
    federation = small_federation()
    first, second = (train_shared_model(federation, Seed(4), None) for _ in range(2))
    flows = federation.recipient.unlabeled
    np.testing.assert_array_equal(first.embed(flows), second.embed(flows))
    np.testing.assert_allclose(np.linalg.norm(first.embed(flows), axis=1), 1, rtol=1e-5)
    assert first.trust.shape == (2,)


def test_the_learning_rate_falls_from_its_start_towards_the_final_share() -> None:
    rates = [round_rate(Seed(number)) for number in range(21)]
    assert rates[0] == pytest.approx(0.003)
    assert rates[20] == pytest.approx(0.0006)
    assert rates == sorted(rates, reverse=True)


def test_long_updates_are_shortened_and_others_are_kept() -> None:
    own, short = tensor(1.0, 0.0), tensor(0.0, 1.0)
    found = clip_updates(RoundUpdates(own, (short, tensor(30.0, 40.0), tensor(0, 0))))
    np.testing.assert_allclose(array(found.peers[0]), array(short))
    np.testing.assert_allclose(array(found.peers[1]), [0.9, 1.2], rtol=1e-6)
    np.testing.assert_allclose(array(found.peers[2]), 0)


def test_many_long_updates_cannot_raise_the_limit_beyond_the_own_update() -> None:
    huge = tensor(1000.0, 0.0)
    found = clip_updates(RoundUpdates(tensor(1.0, 0.0), (huge, huge, huge)))
    assert np.linalg.norm(array(found.peers[0])) == pytest.approx(1.5 * 2)


def test_trust_falls_with_the_margin_and_ends_at_zero() -> None:
    assert trust_change(Margin(0.3)) == 1
    assert trust_change(Margin(-0.025)) == pytest.approx(math.exp(-1))
    assert trust_change(Margin(-0.06)) == 0


def test_an_untrusted_peer_does_not_change_the_model() -> None:
    updates = RoundUpdates(tensor(1.0), (tensor(3.0), tensor(100.0)))
    assert combine_updates(updates, np.array([1.0, 0.0])).item() == pytest.approx(2)


def test_the_margin_is_larger_when_classes_are_apart() -> None:
    classes = np.repeat(np.arange(3), 4)
    apart = np.eye(3)[classes]
    mixed = apart + np.random.default_rng(0).normal(0, 0.6, apart.shape)
    mixed /= np.linalg.norm(mixed, axis=1, keepdims=True)
    count = ClassCount(3)
    assert class_margin(apart, classes, count) == pytest.approx(1)
    assert class_margin(mixed, classes, count) < 1


def test_peers_are_assessed_only_in_the_configured_rounds() -> None:
    shorten_training()
    change_study("aggregation", "margin_spread", value=1e-9)
    change_study("aggregation", "trust_memory", value=0)
    trust = train_shared_model(small_federation(), Seed(0), None).trust
    np.testing.assert_allclose(trust * (1 - trust), 0, atol=1e-6)


def test_reversed_updates_change_the_shared_model_and_the_clean_run_does_not() -> None:
    shorten_training()
    federation = small_federation()
    plan = AttackPlan(kind=Attack.REVERSED_UPDATES, dishonest=SiteCount(1))
    unrelated = AttackPlan(kind=Attack.RANDOM_LABELS, dishonest=SiteCount(1))
    clean, same, reversed_model = (
        train_shared_model(federation, Seed(0), attack).embed(federation.recipient.unlabeled)
        for attack in (None, unrelated, plan)
    )
    np.testing.assert_array_equal(clean, same)
    assert not np.allclose(clean, reversed_model)


def test_a_part_left_out_of_the_training_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    shorten_training()
    federation = small_federation()

    def refuse(_updates: RoundUpdates) -> RoundUpdates:
        raise AssertionError("updates were clipped")

    np.testing.assert_array_equal(train_shared_model(federation, Seed(0)).trust, 1)
    gated = train_shared_model(federation, Seed(0), change=TrainingChange.WITH_REPRESENTATION_GATE)
    assert np.any(gated.trust < 1)
    monkeypatch.setattr(rounds, "clip_updates", refuse)
    unclipped = train_shared_model(
        federation, Seed(0), change=TrainingChange.WITHOUT_UPDATE_CLIPPING
    )
    assert unclipped.peers
    with pytest.raises(AssertionError, match="clipped"):
        train_shared_model(federation, Seed(0), change=TrainingChange.WITHOUT_PRIOR_ADJUSTMENT)


def test_without_prior_adjustment_no_group_is_favoured() -> None:
    shorten_training(rounds=1)
    federation = small_federation()
    adjusted, plain = (
        train_shared_model(federation, Seed(0), change=change)
        for change in (None, TrainingChange.WITHOUT_PRIOR_ADJUSTMENT)
    )
    for peer, bare in zip(adjusted.peers, plain.peers, strict=True):
        assert np.ptp(array(peer.offsets)) > 0
        np.testing.assert_array_equal(array(bare.offsets), 0)
