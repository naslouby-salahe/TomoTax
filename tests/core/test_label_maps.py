import numpy as np
import pytest

from tomotax.core.label_maps import (
    LabeledAnswers,
    UnlabeledEvidence,
    anchored_label_map,
    blend_label_maps,
    certainty_weights,
    smoothed_label_map,
    transported_label_map,
    unlabeled_joint,
)
from tomotax.types import ClassCount, Share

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
