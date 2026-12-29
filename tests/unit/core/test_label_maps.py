from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tests.support.peers import FIRST_SPLIT, SECOND_SPLIT, answer, view_of
from tests.support.raw_data import HOST_CLASSES
from tests.support.workspace import change_study
from tomotax.core.fusion import PeerView, fuse
from tomotax.core.label_maps import (
    LabeledAnswers,
    UnlabeledEvidence,
    anchored_label_map,
    blend_label_maps,
    certainty_weights,
    code_statistics,
    correct_prior,
    count_recoverable_classes,
    estimate_shift,
    is_recovery_unique,
    recovery_gap,
    smoothed_label_map,
    transported_label_map,
    unlabeled_joint,
)
from tomotax.datasets.taxonomies import peer_views, share_views, site_condition
from tomotax.types import (
    ClassCount,
    ClassName,
    ClassShares,
    ConditionName,
    DataIntegrityError,
    Dataset,
    PriorWeight,
    Probabilities,
    Share,
)

CLASSES = np.repeat(np.arange(3), 20)
GROUPS = np.array([0, 1, 1])


def _labeled(noise: float) -> LabeledAnswers:
    random = np.random.default_rng(0).dirichlet([1, 1], len(CLASSES))
    answers = (1 - noise) * np.eye(2)[GROUPS[CLASSES]] + noise * random
    return LabeledAnswers(answers, CLASSES, ClassCount(3))


def test_both_estimates_recover_which_group_holds_each_class() -> None:
    for estimate in (transported_label_map, smoothed_label_map):
        found = estimate(_labeled(0.2))
        np.testing.assert_allclose(found.sum(axis=1), 1)
        np.testing.assert_array_equal(found.argmax(axis=1), GROUPS)
        assert np.all(found > 0)


def test_transport_removes_the_noise_that_averaging_keeps() -> None:
    truth = np.eye(2)[GROUPS]
    noisy = _labeled(0.4)
    transported = np.abs(transported_label_map(noisy) - truth).mean()
    averaged = np.abs(smoothed_label_map(noisy) - truth).mean()
    assert transported < averaged / 2


def test_a_class_with_few_labels_is_pulled_to_the_average_answer() -> None:
    few = LabeledAnswers(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0, 1]), ClassCount(2))
    np.testing.assert_allclose(smoothed_label_map(few), [[0.75, 0.25], [0.25, 0.75]])


def test_certainty_weights_bound_uniform_and_sharp_beliefs() -> None:
    beliefs = np.array([[1 / 3, 1 / 3, 1 / 3], [1.0, 0.0, 0.0]])
    weights = certainty_weights(beliefs)
    assert weights[0] == 0.1
    assert weights[1] == pytest.approx(1.0)


def test_anchored_refinement_is_row_stochastic_and_column_equivariant() -> None:
    labeled = _labeled(0.2)
    beliefs = np.eye(3)[CLASSES]
    weights = np.ones(len(CLASSES))
    joint = unlabeled_joint(UnlabeledEvidence(labeled.answers, beliefs, weights))
    found = anchored_label_map(labeled, joint)
    np.testing.assert_allclose(found.sum(axis=1), 1)
    np.testing.assert_array_equal(found.argmax(axis=1), GROUPS)
    swapped_labeled = LabeledAnswers(labeled.answers[:, ::-1], CLASSES, ClassCount(3))
    swapped_joint = unlabeled_joint(UnlabeledEvidence(swapped_labeled.answers, beliefs, weights))
    np.testing.assert_allclose(anchored_label_map(swapped_labeled, swapped_joint), found[:, ::-1])


def test_blend_label_maps_interpolates_and_normalizes() -> None:
    first = np.array([[0.9, 0.1], [0.2, 0.8]])
    second = np.array([[0.5, 0.5], [0.4, 0.6]])
    blended = blend_label_maps(first, second, Share(0.5))
    np.testing.assert_allclose(blended.sum(axis=1), 1)
    np.testing.assert_allclose(blended, [[0.7, 0.3], [0.3, 0.7]])


LABEL_MAP = np.array([[0.9, 0.1, 0.0], [0.1, 0.8, 0.1], [0.05, 0.05, 0.9]])


def _beliefs() -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    classes = np.arange(600) % 3
    noise = np.random.default_rng(1).dirichlet(np.ones(3), 600)
    return 0.7 * np.eye(3)[classes] + 0.3 * noise


def test_equal_class_mixes_leave_the_ratios_at_one() -> None:
    beliefs = _beliefs()
    np.testing.assert_array_equal(
        estimate_shift(answer(beliefs, LABEL_MAP, np.ones(3)), LABEL_MAP, beliefs), 1
    )


def test_a_skewed_peer_is_detected_with_the_right_order() -> None:
    beliefs, true = _beliefs(), np.array([0.1, 1.0, 10.0])
    found = estimate_shift(answer(beliefs, LABEL_MAP, true), LABEL_MAP, beliefs)
    assert np.all(np.diff(found) > 0)
    np.testing.assert_allclose(np.log(found).mean(), 0, atol=1e-9)


def test_even_beliefs_carry_no_information() -> None:
    even = np.full((9, 3), 1 / 3)
    np.testing.assert_array_equal(estimate_shift(np.eye(3)[[0] * 9], LABEL_MAP, even), 1)


def test_shift_estimation_rejects_failed_or_invalid_solver_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scipy.optimize

    results = (
        SimpleNamespace(success=False, x=np.ones(3)),
        SimpleNamespace(success=True, x=None),
        SimpleNamespace(success=True, x=np.full(3, np.nan)),
        SimpleNamespace(success=True, x=np.zeros(2)),
        SimpleNamespace(success=True, x=np.full(3, 1000.0)),
    )
    beliefs = _beliefs()
    answers = answer(beliefs, LABEL_MAP, np.ones(3))
    for result in results:
        monkeypatch.setattr(scipy.optimize, "minimize", Mock(return_value=result))
        with pytest.raises(DataIntegrityError, match="shift"):
            estimate_shift(answers, LABEL_MAP, beliefs)


def test_shift_estimation_rejects_nonfinite_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    import scipy.optimize

    monkeypatch.setattr(
        scipy.optimize, "minimize", Mock(return_value=SimpleNamespace(success=True, x=np.zeros(3)))
    )
    answers = np.eye(3)[[0] * 9]
    beliefs = np.full((9, 3), 1 / 3)
    for invalid in (
        (np.full_like(answers, np.nan), LABEL_MAP, beliefs),
        (np.full_like(answers, -np.inf), LABEL_MAP, beliefs),
        (np.full_like(answers, np.inf), LABEL_MAP, beliefs),
        (answers, np.full_like(LABEL_MAP, np.nan), beliefs),
        (answers, np.full_like(LABEL_MAP, -np.inf), beliefs),
        (answers, LABEL_MAP, np.full_like(beliefs, np.nan)),
        (answers, LABEL_MAP, np.full_like(beliefs, -np.inf)),
        (answers, LABEL_MAP, np.full_like(beliefs, np.inf)),
    ):
        with pytest.raises(DataIntegrityError, match="shift"):
            estimate_shift(*invalid)


def test_a_rare_class_is_answered_less_often_after_the_correction() -> None:
    classes = np.repeat(np.arange(3), [900, 60, 40])
    likelihoods = 0.2 * np.eye(3)[classes]
    likelihoods += 0.8 * np.random.default_rng(2).dirichlet(np.ones(3), 1000)
    corrected = correct_prior(likelihoods)
    np.testing.assert_allclose(corrected.sum(axis=1), 1)
    wrong = np.not_equal(likelihoods.argmax(axis=1), classes)
    still_wrong = np.not_equal(corrected.argmax(axis=1), classes)
    assert np.sum(still_wrong[:900]) < np.sum(wrong[:900])
    before = np.abs(likelihoods.mean(axis=0) - np.array([0.9, 0.06, 0.04]))
    after = np.abs(corrected.mean(axis=0) - np.array([0.9, 0.06, 0.04]))
    assert np.sum(after) < np.sum(before)


def test_an_even_class_mix_is_not_corrected() -> None:
    answers = np.tile(np.eye(3) * 0.7 + 0.1, (5, 1))
    np.testing.assert_allclose(correct_prior(answers), answers)


@pytest.mark.parametrize(
    ("condition", "rank", "distance"),
    [
        ("two_views", 8, 0),
        ("two_views_four_peers", 8, 0),
        ("standard", 9, 0),
        ("four_views_six_peers", 9, 0),
        ("full_rank", 10, 2),
        ("unbalanced", 10, 1),
    ],
)
def test_more_views_raise_the_rank_and_more_peers_alone_do_not(
    condition: str, rank: int, distance: int
) -> None:
    chosen = site_condition(Dataset.TON_IOT, ConditionName(condition))
    classes = tuple(map(ClassName, HOST_CLASSES))
    views = share_views(peer_views(Dataset.TON_IOT, chosen.views, classes), chosen.peers)
    found = code_statistics([view.label_map for view in views], classes)
    assert (found.rank, found.smallest_distance) == (rank, distance)


def test_full_rank_maps_identify_every_class() -> None:
    first = np.eye(3)
    second = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    found = code_statistics([first, second], tuple(map(ClassName, "abcd"[: len(first)])))
    assert (found.rank, found.smallest_distance) == (3, 1)


def test_distinct_groups_do_not_imply_full_rank() -> None:
    first = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    second = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    found = code_statistics([first, second], tuple(map(ClassName, "abcd"[: len(first)])))
    assert (found.rank, found.smallest_distance) == (3, 1)


EVEN = np.ones(3)
SHIFT = np.array([0.4, 1.0, 2.5])
TRUTH = np.array([0.5, 0.3, 0.2])
STARTS = np.array([[0.6, 0.2, 0.2], [0.1, 0.1, 0.8]])


def _solutions(views: tuple[PeerView, ...], strength: float = 1e-8) -> Probabilities:
    change_study("fusion", "iterations", value=4000)
    return fuse(STARTS, views, PriorWeight(strength))


@pytest.mark.parametrize("shift", [EVEN, SHIFT])
def test_the_solver_finds_the_truth_when_recovery_is_unique(shift: ClassShares) -> None:
    maps, shifts = (FIRST_SPLIT, SECOND_SPLIT), (shift, shift)
    assert is_recovery_unique(maps, shifts, TRUTH)
    truth = np.tile(TRUTH, (2, 1))
    found = _solutions(tuple(view_of(truth, label_map, shift) for label_map in maps))
    np.testing.assert_allclose(found, truth, atol=5e-3)


def test_the_solver_depends_on_its_start_when_the_rank_is_too_low() -> None:
    assert not is_recovery_unique((FIRST_SPLIT,), (EVEN,), TRUTH)
    assert recovery_gap((FIRST_SPLIT,), (EVEN,), TRUTH) == pytest.approx(0.3)
    found = _solutions((view_of(np.tile(TRUTH, (2, 1)), FIRST_SPLIT),))
    np.testing.assert_allclose(found[:, 0], 0.5, atol=5e-3)
    assert not np.allclose(found[:1], found[1:], atol=0.05)


def test_full_rank_is_not_enough_when_every_peer_lacks_the_same_class() -> None:
    label_map, missing = np.eye(3) * 0.94 + 0.02, np.array([1.0, 1.0, 0.0])
    truth = np.array([0.5, 0.5, 0.0])
    assert np.linalg.matrix_rank(label_map) == 3
    assert is_recovery_unique((label_map,), (EVEN,), truth)
    assert not is_recovery_unique((label_map,), (missing,), truth)
    assert recovery_gap((label_map,), (missing,), truth) == pytest.approx(1)
    found = _solutions((view_of(np.tile(truth, (2, 1)), label_map, missing),), strength=0.01)
    assert not np.allclose(found[:1], found[1:], atol=0.3)


def test_one_peer_that_knows_the_missing_class_restores_recovery() -> None:
    label_map, missing = np.eye(3), np.array([1.0, 1.0, 0.0])
    assert is_recovery_unique((label_map, label_map), (missing, EVEN), TRUTH)
    assert count_recoverable_classes((label_map,), (missing,)) == 0
    assert count_recoverable_classes((label_map, label_map), (missing, EVEN)) == 3


def test_classes_can_be_recoverable_although_mixtures_are_not() -> None:
    first = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    second = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    maps, shifts = (first, second), (np.ones(4), np.ones(4))
    assert count_recoverable_classes(maps, shifts) == 4
    assert recovery_gap(maps, shifts, np.full(4, 0.25)) == pytest.approx(0.25)


def test_solver_failure_does_not_claim_unique_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    import scipy.optimize

    results = (
        SimpleNamespace(success=False, x=np.zeros(3)),
        SimpleNamespace(success=True, x=None),
        SimpleNamespace(success=True, x=np.full(3, np.nan)),
        SimpleNamespace(success=True, x=np.zeros(2)),
    )
    for result in results:
        monkeypatch.setattr(scipy.optimize, "linprog", Mock(return_value=result))
        with pytest.raises(DataIntegrityError, match="recoverability"):
            is_recovery_unique((FIRST_SPLIT,), (EVEN,), TRUTH)
