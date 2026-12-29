from dataclasses import replace

import numpy as np
import pytest

from tests.support.peers import FIRST_SPLIT, SECOND_SPLIT, view_of
from tests.support.workspace import change_study
from tomotax.core.fusion import (
    PeerView,
    check_against_own_model,
    disagreement,
    divide_on_simplex,
    fuse,
    fuse_cauchy,
    informative_weight,
    smooth_prior,
    usual_disagreement,
)
from tomotax.types import MeasureVector, PriorWeight, Probabilities

EVEN = np.full((3, 3), 1 / 3)
SHIFT = np.array([0.4, 1.0, 2.5])


def test_simplex_is_invariant_to_common_load() -> None:
    # Construct pulls from a known optimum and its Lagrange multiplier.
    expected = np.array([[0.2, 0.3, 0.5], [0.1, 0.4, 0.5]])
    loads = np.array([[1.0, 0.0, 3.0], [2.0, 2.0, 2.0]])
    pulls = expected * (loads + 0.17)
    for common in (0, 2**34):
        np.testing.assert_allclose(
            divide_on_simplex(pulls, loads + common), expected, atol=1e-14, rtol=0
        )


def _loss(
    found: Probabilities, prior: Probabilities, views: tuple[PeerView, ...], strength: float
) -> MeasureVector:
    start = smooth_prior(prior)
    total = strength * np.sum(start * np.log(start / found), axis=1)
    for view in views:
        expected = found @ (view.shift[:, None] * view.label_map)
        expected /= (found @ view.shift)[:, None]
        total += view.weights * np.sum(view.answers * np.log(view.answers / expected), axis=1)
    return total


@pytest.mark.parametrize("shift", [np.ones(3), SHIFT])
def test_two_coarse_peers_together_identify_every_class(shift: MeasureVector) -> None:
    change_study("fusion", "iterations", value=3000)
    truth = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    views = (view_of(truth, FIRST_SPLIT, shift), view_of(truth, SECOND_SPLIT, shift))
    found = fuse(EVEN, views, PriorWeight(1e-7))
    np.testing.assert_allclose(found, truth, atol=2e-3)


def test_one_coarse_peer_cannot_separate_the_classes_it_merges() -> None:
    truth = np.array([[0.0, 1.0, 0.0]])
    found = fuse(EVEN[:1], (view_of(truth, FIRST_SPLIT),), PriorWeight(0.01))
    np.testing.assert_allclose(found[:, 1], found[:, 2])
    assert np.all(found[:, 1] > 0.45)


@pytest.mark.parametrize("shift", [np.ones(3), SHIFT])
def test_the_loss_never_rises(shift: MeasureVector) -> None:
    generator = np.random.default_rng(3)
    prior = generator.dirichlet(np.ones(3), 40)
    truth = generator.dirichlet(np.ones(3), 40)
    views = (view_of(truth, FIRST_SPLIT, shift), view_of(prior[::-1], SECOND_SPLIT, shift))
    losses = [_loss(smooth_prior(prior), prior, views, 0.2)]
    for iterations in range(1, 12):
        change_study("fusion", "iterations", value=iterations)
        losses.append(_loss(fuse(prior, views, PriorWeight(0.2)), prior, views, 0.2))
    assert np.all(np.diff(np.stack(losses), axis=0) < 1e-10)


def test_full_rank_is_not_enough_when_every_peer_lacks_a_class() -> None:
    label_map = np.eye(3) * 0.94 + 0.02
    missing = np.array([1.0, 1.0, 0.0])
    truth, other = np.array([[0.5, 0.5, 0.0]]), np.array([[0.05, 0.05, 0.9]])
    assert np.linalg.matrix_rank(label_map) == 3
    view = view_of(truth, label_map, missing)
    np.testing.assert_allclose(view.answers, view_of(other, label_map, missing).answers)
    np.testing.assert_allclose(disagreement(other, view), 0, atol=1e-6)


def test_a_strong_prior_wins_over_a_peer() -> None:
    prior, truth = np.array([[0.9, 0.05, 0.05]]), np.array([[0.0, 0.0, 1.0]])
    view = view_of(truth, FIRST_SPLIT)
    np.testing.assert_allclose(
        fuse(prior, (view,), PriorWeight(1e6)), smooth_prior(prior), atol=1e-4
    )


def test_the_inner_search_has_converged_even_under_strong_label_shift() -> None:
    generator = np.random.default_rng(0)
    prior = generator.dirichlet(np.full(10, 0.3), 1000)
    views: list[PeerView] = []
    for groups in (6, 5, 3, 3):
        members = np.concatenate([np.arange(groups), generator.integers(0, groups, 10 - groups)])
        shift = np.maximum(generator.dirichlet(np.full(10, 0.2)) * 10, 1e-3)
        answers = generator.dirichlet(np.full(groups, 0.3), 1000)
        label_map = np.eye(groups)[members] * 0.94 + 0.06 / groups
        views.append(PeerView(answers, label_map, shift / shift.mean(), np.ones(1000)))
    found = fuse(prior, tuple(views), PriorWeight(0.05))
    change_study("fusion", "newton_steps", value=300)
    np.testing.assert_allclose(found, fuse(prior, tuple(views), PriorWeight(0.05)), atol=1e-6)


def _cauchy_loss(
    found: Probabilities, prior: Probabilities, views: tuple[PeerView, ...], strength: float
) -> MeasureVector:
    start = smooth_prior(prior)
    scale_sq = 2.0**2
    total = strength * np.sum(start * np.log(start / found), axis=1)
    for view in views:
        expected = found @ (view.shift[:, None] * view.label_map)
        expected /= (found @ view.shift)[:, None]
        kl = np.maximum(np.sum(view.answers * np.log(view.answers / expected), axis=1), 0)
        total += view.weights * (scale_sq / 2) * np.log1p(kl / scale_sq)
    return total


@pytest.mark.parametrize("shift", [np.ones(3), SHIFT])
def test_cauchy_fusion_never_raises_its_objective(shift: MeasureVector) -> None:
    generator = np.random.default_rng(7)
    prior = generator.dirichlet(np.ones(3), 40)
    truth = generator.dirichlet(np.ones(3), 40)
    views = (view_of(truth, FIRST_SPLIT, shift), view_of(prior[::-1], SECOND_SPLIT, shift))
    losses = [_cauchy_loss(smooth_prior(prior), prior, views, 0.2)]
    for iterations in range(1, 12):
        change_study("fusion", "iterations", value=iterations)
        losses.append(_cauchy_loss(fuse_cauchy(prior, views, PriorWeight(0.2)), prior, views, 0.2))
    assert np.all(np.diff(np.stack(losses), axis=0) < 1e-10)


def test_cauchy_fusion_moves_less_for_an_extreme_outlier_peer() -> None:
    prior = np.array([[0.8, 0.1, 0.1]])
    honest = view_of(np.array([[0.8, 0.1, 0.1]]), FIRST_SPLIT)
    outlier = view_of(np.array([[0.0, 0.0, 1.0]]), SECOND_SPLIT)
    standard = fuse(prior, (honest, outlier), PriorWeight(0.1))
    cauchy = fuse_cauchy(prior, (honest, outlier), PriorWeight(0.1))
    assert cauchy[0, 0] > standard[0, 0]


CLASSES = np.repeat(np.arange(2), 30)


def test_a_peer_is_weighed_by_what_its_answers_say_about_the_classes() -> None:
    clear = np.eye(2)[CLASSES]
    noise = np.random.default_rng(0).dirichlet([1, 1], 60)
    average = np.full((60, 2), 0.5)
    assert informative_weight(clear, clear, average) == 1
    assert informative_weight(noise, average, average) == 0
    assert informative_weight(noise, clear, average) == 0


def test_a_peer_that_never_changes_its_answer_has_no_weight() -> None:
    average = np.full((60, 2), 0.5)
    assert informative_weight(average, average, average) == 0


def test_renaming_the_groups_of_a_peer_keeps_its_weight() -> None:
    noise = np.random.default_rng(0).dirichlet([1, 1], 60)
    answers = 0.8 * np.eye(2)[CLASSES] + 0.2 * noise
    expected, average = np.eye(2)[CLASSES], np.full((60, 2), 0.5)
    kept = informative_weight(answers, expected, average)
    renamed = informative_weight(answers[:, ::-1], expected[:, ::-1], average)
    assert renamed == pytest.approx(kept)


def test_only_unusual_disagreement_lowers_a_weight() -> None:
    prior = np.array([[0.9, 0.05, 0.05], [0.9, 0.05, 0.05]])
    truth = np.array([[0.9, 0.05, 0.05], [0.0, 0.0, 1.0]])
    view = view_of(truth, FIRST_SPLIT)
    limit = usual_disagreement(disagreement(prior[:1], view_of(truth[:1], FIRST_SPLIT)))
    weights = check_against_own_model(prior, view, limit)
    assert weights[0] == 1
    assert 0 < weights[1] < 0.1


def test_dishonest_peers_move_the_result_by_a_limited_amount() -> None:
    prior = np.random.default_rng(2).dirichlet(np.ones(3), 200)
    lies = np.eye(3)[np.random.default_rng(3).integers(0, 3, 200)]
    limit, strength = np.array([0.05]), PriorWeight(0.2)
    honest = (view_of(lies, FIRST_SPLIT), view_of(lies, SECOND_SPLIT))
    views = tuple(
        replace(view, weights=check_against_own_model(prior, view, limit)) for view in honest
    )
    found, start = fuse(prior, views, strength), smooth_prior(prior)
    moved = np.sum(start * np.log(start / found), axis=1)
    assert np.all(moved <= 2 * 0.05 / strength + 1e-9)


def test_small_anchor_sets_use_the_less_extreme_disagreement_quantile() -> None:
    spread = np.linspace(0, 10, 50)
    small = usual_disagreement(spread)
    large = usual_disagreement(np.linspace(0, 10, 200))
    assert small[0] == pytest.approx(np.quantile(spread, 0.95))
    assert large[0] == pytest.approx(np.quantile(np.linspace(0, 10, 200), 0.99))
