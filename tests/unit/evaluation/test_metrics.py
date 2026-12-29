import numpy as np
import pytest

from tests.support.outcomes import outcome
from tomotax.evaluation.metrics import (
    ClassRoles,
    DetectionQuality,
    attacked_cohort,
    class_f1,
    collect_evidence,
    count_confusions,
    measure_detection,
    measured,
)
from tomotax.types import (
    ClassCount,
    ClassIndex,
    ClassName,
    ClassVector,
    ConditionName,
    InvalidValueError,
    Measure,
    Probabilities,
)

ROLES = ClassRoles(ClassIndex(0), (ClassIndex(2),))
PROBABILITIES = np.array(
    [[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.6, 0.2, 0.2]]
)
CLASSES = np.array([0, 0, 1, 2, 2])


def _measure(scores: Probabilities, labels: ClassVector, roles: ClassRoles) -> DetectionQuality:
    names = tuple(ClassName(str(i)) for i in range(len(scores.T)))
    return measure_detection(collect_evidence(scores, labels, roles, names))


def test_every_measure_matches_a_count_by_hand() -> None:
    found = _measure(PROBABILITIES, CLASSES, ROLES)
    assert found.macro_f1 == pytest.approx((1 / 2 + 2 / 3 + 2 / 3) / 3)
    assert found.benign_false_positive_rate == 0.5
    assert found.critical_recall == 0.5
    assert found.critical_called_benign == 0.5
    assert found.calibration_error == pytest.approx((0.6 + 0.7 + 0.6) / 5)


def test_confident_and_right_predictions_are_perfect() -> None:
    found = _measure(np.eye(3), np.arange(3), ROLES)
    assert found.macro_f1 == found.critical_recall == 1
    assert found.calibration_error == found.benign_false_positive_rate == 0


def test_calibration_error_is_the_gap_between_confidence_and_accuracy() -> None:
    probabilities = np.tile([0.75, 0.25], (4, 1))
    roles = ClassRoles(ClassIndex(0), (ClassIndex(1),))
    assert _measure(
        probabilities, np.array([0, 0, 0, 1]), roles
    ).calibration_error == pytest.approx(0)
    assert _measure(
        probabilities, np.array([0, 1, 1, 1]), roles
    ).calibration_error == pytest.approx(0.5)


def test_confusions_count_true_classes_in_rows() -> None:
    confusions = count_confusions(np.array([0, 1, 1]), np.array([0, 0, 1]), ClassCount(2))
    assert confusions.tolist() == [[1, 0], [1, 1]]
    np.testing.assert_allclose(class_f1(confusions), [2 / 3, 2 / 3])


@pytest.mark.parametrize(
    ("predictions", "labels", "reason"),
    [(2, 2, "Every class"), (1, 3, "one prediction"), (3, 1, "one prediction")],
)
def test_scoring_requires_coverage_and_aligned_rows(
    predictions: int, labels: int, reason: str
) -> None:
    with pytest.raises(InvalidValueError, match=reason):
        _measure(np.eye(3)[:predictions], np.arange(labels), ROLES)


def test_imbalanced_classes_use_their_own_denominators() -> None:
    truth = np.repeat(np.arange(3), [1000, 10, 1])
    decisions = np.array([0] * 999 + [1] + [1] * 8 + [2, 0, 0])
    quality = _measure(
        np.eye(3)[decisions], truth, ClassRoles(ClassIndex(0), (ClassIndex(1), ClassIndex(2)))
    )
    assert quality.benign_false_positive_rate == 1 / 1000
    assert quality.critical_recall == pytest.approx((8 / 10 + 0) / 2)
    assert quality.critical_called_benign == pytest.approx((1 / 10 + 1) / 2)
    assert quality.macro_f1 == pytest.approx((1998 / 2001 + 16 / 19 + 0) / 3)
    assert quality.calibration_error == pytest.approx(4 / 1011)


@pytest.mark.parametrize("bad", [[0.7, 0.7, 0], [-0.1, 0.6, 0.5], [np.nan, 0, 1]])
def test_invalid_probabilities_are_rejected(bad: list[float]) -> None:
    scores = np.eye(3)
    scores[1] = bad
    with pytest.raises(InvalidValueError, match="probabilities"):
        _measure(scores, np.arange(3), ROLES)


@pytest.mark.parametrize("critical", [(), (0,), (2, 2), (3,)])
def test_critical_classes_must_be_distinct_attacks(critical: tuple[int, ...]) -> None:
    roles = ClassRoles(ClassIndex(0), tuple(map(ClassIndex, critical)))
    with pytest.raises(InvalidValueError, match="class roles"):
        _measure(PROBABILITIES, CLASSES, roles)


@pytest.mark.parametrize("bad", [[0, 1, 3], [0, 1, -1], [0, 1, 1.5]])
def test_labels_must_be_valid_integer_class_indices(bad: list[float]) -> None:
    with pytest.raises(InvalidValueError, match="Test labels"):
        _measure(np.eye(3), np.array(bad), ROLES)


def test_saved_counts_reproduce_all_measures_without_predictions() -> None:
    names = tuple(map(ClassName, ("benign", "other", "critical")))
    evidence = collect_evidence(PROBABILITIES, CLASSES, ROLES, names)
    restored = type(evidence).model_validate_json(evidence.model_dump_json())
    assert restored.confusion == ((1, 1, 0), (0, 1, 0), (1, 0, 1))
    assert restored.classes == names
    assert sum(item.flows for item in restored.bins) == 5
    assert sum(item.correct for item in restored.bins) == 3
    assert sum(item.confidence_sum for item in restored.bins) == pytest.approx(3.7)
    assert measure_detection(restored) == _measure(PROBABILITIES, CLASSES, ROLES)


def test_inconsistent_calibration_totals_are_rejected() -> None:
    names = tuple(map(ClassName, ("benign", "other", "critical")))
    evidence = collect_evidence(PROBABILITIES, CLASSES, ROLES, names)
    invalid = evidence.model_copy(update={"bins": ()})
    with pytest.raises(InvalidValueError, match="totals disagree"):
        measure_detection(invalid)
    impossible = evidence.model_copy(update={"bins": evidence.bins[::-1]})
    with pytest.raises(InvalidValueError, match="Invalid calibration"):
        measure_detection(impossible)


def test_every_measure_is_reported() -> None:
    values = measured(outcome(0, 0.5))
    assert set(values) == set(Measure)
    assert values[Measure.MACRO_F1] == 0.5
    assert values[Measure.BENIGN_FALSE_POSITIVE_RATE] == 0.1
    assert values[Measure.CRITICAL_CALLED_BENIGN] == 0.02
    assert values[Measure.EXCHANGED_KIBIBYTES] == 12


def test_the_dishonest_share_is_read_from_the_condition() -> None:
    cohort = attacked_cohort(ConditionName("random labels, 2 of 8 peers"))
    assert cohort is not None
    assert (cohort.attack, cohort.dishonest, cohort.peers) == ("random labels", 2, 8)
    assert cohort.dishonest_share() == 0.25
    assert attacked_cohort(ConditionName("8 peers")) is None
