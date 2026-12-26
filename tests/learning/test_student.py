from dataclasses import replace

import numpy as np
import pytest

from tests.support.federations import small_federation
from tests.support.workspace import change_study
from tomotax.learning import student
from tomotax.learning.student import certainty, distill, distill_network
from tomotax.learning.trees import LabeledFlows, TreeModel, train_trees
from tomotax.types import InvalidValueError, Seed, StudentKind, ThreadCount, TreeRole

CLASSES = np.array([0, 1, 2] * 40)
TARGETS = np.eye(3)[CLASSES] * 0.94 + 0.02


def test_certain_targets_weigh_more_and_even_ones_keep_a_minimum() -> None:
    found = certainty(np.array([[1.0, 0.0, 0.0], [0.8, 0.1, 0.1], [1 / 3, 1 / 3, 1 / 3]]))
    np.testing.assert_allclose(found[[0, 2]], [1, 0.15])
    assert np.all(np.diff(found) < 0)


@pytest.mark.parametrize("kind", StudentKind)
def test_the_student_repeats_its_teacher_without_embeddings_or_peers(kind: StudentKind) -> None:
    recipient = small_federation().recipient
    found = distill(recipient, TARGETS, Seed(0), kind).predict(recipient.unlabeled)
    np.testing.assert_array_equal(found.argmax(axis=1), CLASSES)


def test_a_network_can_be_the_student() -> None:
    recipient = small_federation().recipient
    found = distill_network(recipient, TARGETS, Seed(0)).predict(recipient.unlabeled)
    np.testing.assert_array_equal(found.argmax(axis=1), CLASSES)


def test_a_wrong_teacher_is_followed_on_unlabeled_flows() -> None:
    recipient = small_federation().recipient
    swapped = np.array([0, 2, 1])[CLASSES]
    found = distill(recipient, np.eye(3)[swapped], Seed(0), StudentKind.TREES)
    agreement = np.equal(found.predict(recipient.unlabeled).argmax(axis=1), swapped)
    assert np.mean(agreement) > 0.7


def _lesson(monkeypatch: pytest.MonkeyPatch, kind: StudentKind) -> LabeledFlows:
    lessons: list[LabeledFlows] = []

    def remember(role: TreeRole, training: LabeledFlows, seed: Seed) -> TreeModel:
        lessons.append(training)
        return train_trees(role, training, seed)

    change_study("trees", "student", "rounds", value=2)
    monkeypatch.setattr(student, "train_trees", remember)
    targets = np.where(np.arange(120)[:, None] < 60, TARGETS, [[0.5, 0.3, 0.2]])
    _ = distill(small_federation().recipient, targets, Seed(0), kind)
    return lessons[0]


def test_even_weights_ignore_how_certain_a_target_is(monkeypatch: pytest.MonkeyPatch) -> None:
    full, even = (
        _lesson(monkeypatch, kind) for kind in (StudentKind.TREES, StudentKind.EVEN_WEIGHTS)
    )
    clear, vague = slice(0, 1), slice(-18, -15)
    assert np.sum(full.weights[clear]) > 2 * np.sum(full.weights[vague])
    np.testing.assert_allclose(np.sum(even.weights[clear]) / 0.96, np.sum(even.weights[vague]))
    np.testing.assert_allclose(np.sum(full.weights), np.sum(even.weights))


def test_without_labeled_flows_only_the_targets_are_learned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full, unlabeled = (
        _lesson(monkeypatch, kind) for kind in (StudentKind.TREES, StudentKind.UNLABELED_ONLY)
    )
    assert len(full.flows) == len(unlabeled.flows) + 15
    np.testing.assert_allclose(np.sum(full.weights[-15:]) / np.sum(full.weights), 0.25)
    np.testing.assert_allclose(np.sum(unlabeled.weights), 120)


def test_full_distribution_preserves_tail_mass_and_anchor_budget() -> None:
    recipient = small_federation().recipient
    targets = np.full_like(TARGETS, [0.981, 0.018, 0.001])
    lesson = student.distribution_lesson(recipient, targets)
    assert len(lesson.flows) == len(targets) + len(recipient.labeled)
    np.testing.assert_array_equal(lesson.targets[: len(targets)], targets)
    np.testing.assert_array_equal(lesson.targets[len(targets) :], np.eye(3)[recipient.classes])
    assert lesson.weights.sum() == pytest.approx(len(lesson.flows))
    assert lesson.weights[len(targets) :].sum() == pytest.approx(0.25 * len(lesson.flows))
    assert np.ptp(lesson.weights[: len(targets)]) == 0


def test_malformed_teacher_distributions_are_rejected() -> None:
    recipient = small_federation().recipient
    for targets in (TARGETS[:-1], TARGETS[:, :1], -TARGETS, TARGETS / 2, TARGETS * np.nan):
        with pytest.raises(InvalidValueError):
            student.distribution_lesson(recipient, targets)
    invalid = replace(recipient, classes=recipient.classes - 1)
    with pytest.raises(InvalidValueError, match="anchor class"):
        student.distribution_lesson(invalid, TARGETS)


def test_distribution_student_returns_probabilities_for_single_and_batched_flows() -> None:
    site = small_federation().recipient
    first, second = (
        distill(site, TARGETS, Seed(0), StudentKind.FULL_DISTRIBUTION) for _ in range(2)
    )
    result = first.predict(site.unlabeled)
    assert np.isfinite(result).all()
    assert np.all(result >= 0)
    np.testing.assert_allclose(result.sum(axis=1), 1)
    np.testing.assert_allclose(
        first.predict_with_threads(site.unlabeled[:1], ThreadCount(1)), result[:1]
    )
    np.testing.assert_array_equal(result, second.predict(site.unlabeled))
