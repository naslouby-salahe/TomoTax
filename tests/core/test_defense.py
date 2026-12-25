from dataclasses import replace

import numpy as np
import pytest

from tests.support.peers import FIRST_SPLIT, SECOND_SPLIT, view_of
from tomotax.core.defense import (
    check_against_own_model,
    disagreement,
    informative_weight,
    usual_disagreement,
)
from tomotax.core.fusion import fuse, smooth_prior
from tomotax.types import PriorWeight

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
