import numpy as np

from tests.support.federations import small_federation
from tomotax.learning.student import certainty, distill
from tomotax.types import Seed

CLASSES = np.array([0, 1, 2] * 40)


def test_certain_targets_weigh_more_and_even_ones_keep_a_minimum() -> None:
    found = certainty(np.array([[1.0, 0.0, 0.0], [0.8, 0.1, 0.1], [1 / 3, 1 / 3, 1 / 3]]))
    np.testing.assert_allclose(found[[0, 2]], [1, 0.15])
    assert np.all(np.diff(found) < 0)


def test_the_student_repeats_its_teacher_without_embeddings_or_peers() -> None:
    recipient = small_federation().recipient
    targets = np.eye(3)[CLASSES] * 0.94 + 0.02
    student = distill(recipient, targets, Seed(0))
    np.testing.assert_array_equal(student.predict(recipient.unlabeled).argmax(axis=1), CLASSES)


def test_a_wrong_teacher_is_followed_on_unlabeled_flows() -> None:
    recipient = small_federation().recipient
    swapped = np.array([0, 2, 1])[CLASSES]
    student = distill(recipient, np.eye(3)[swapped], Seed(0))
    agreement = np.equal(student.predict(recipient.unlabeled).argmax(axis=1), swapped)
    assert np.mean(agreement) > 0.7
