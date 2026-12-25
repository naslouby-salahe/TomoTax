import numpy as np

from tomotax.core.label_maps import (
    LabeledAnswers,
    smoothed_label_map,
    transported_label_map,
)
from tomotax.types import ClassCount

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
