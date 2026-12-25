import numpy as np
import pytest

from tomotax.evaluation.metrics import (
    ClassRoles,
    calibration_error,
    class_f1,
    count_confusions,
    measure_detection,
)
from tomotax.types import ClassCount, ClassIndex, InvalidValueError

ROLES = ClassRoles(ClassIndex(0), (ClassIndex(2),))
PROBABILITIES = np.array(
    [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.6, 0.2, 0.2]]
)
CLASSES = np.array([0, 0, 1, 2, 2])


def test_every_measure_matches_a_count_by_hand() -> None:
    found = measure_detection(PROBABILITIES, CLASSES, ROLES)
    assert found.macro_f1 == pytest.approx((1 / 2 + 2 / 3 + 2 / 3) / 3)
    assert found.benign_false_positive_rate == 0.5
    assert found.critical_recall == 0.5
    assert found.critical_called_benign == 0.5
    assert found.calibration_error == pytest.approx((0.6 + 0.7 + 0.6) / 5)


def test_confident_and_right_predictions_are_perfect() -> None:
    found = measure_detection(np.eye(3), np.arange(3), ROLES)
    assert found.macro_f1 == found.critical_recall == 1
    assert found.calibration_error == found.benign_false_positive_rate == 0


def test_calibration_error_is_the_gap_between_confidence_and_accuracy() -> None:
    probabilities = np.tile([0.75, 0.25], (4, 1))
    assert calibration_error(probabilities, np.array([0, 0, 0, 1])) == pytest.approx(0)
    assert calibration_error(probabilities, np.array([0, 1, 1, 1])) == pytest.approx(0.5)


def test_confusions_count_true_classes_in_rows() -> None:
    confusions = count_confusions(np.array([0, 1, 1]), np.array([0, 0, 1]), ClassCount(2))
    assert confusions.tolist() == [[1, 0], [1, 1]]
    np.testing.assert_allclose(class_f1(confusions), [2 / 3, 2 / 3])


def test_a_class_without_test_flows_is_rejected() -> None:
    with pytest.raises(InvalidValueError, match="Every class"):
        measure_detection(np.eye(3)[:2], np.arange(2), ROLES)
