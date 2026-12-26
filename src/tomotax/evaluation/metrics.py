from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tomotax.config import study_config
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    ClassIndex,
    ClassVector,
    ConfusionCounts,
    FrozenRecord,
    InvalidValueError,
    MeasureVector,
    Probabilities,
    Share,
)


class DetectionQuality(FrozenRecord):
    macro_f1: Share
    benign_false_positive_rate: Share
    critical_recall: Share
    critical_called_benign: Share
    calibration_error: Share


@dataclass(frozen=True, slots=True)
class ClassRoles:
    benign: ClassIndex
    critical: Sequence[ClassIndex]


def count_confusions(
    classes: ClassVector, predicted: ClassVector, size: ClassCount
) -> ConfusionCounts:
    return np.bincount(classes * size + predicted, minlength=size * size).reshape(size, size)


def class_f1(confusions: ConfusionCounts) -> MeasureVector:
    totals = confusions.sum(axis=0) + confusions.sum(axis=1)
    return 2 * confusions.diagonal() / totals


def calibration_error(probabilities: Probabilities, classes: ClassVector) -> Share:
    bins = study_config().experiments.confidence_bins
    confidence = probabilities.max(axis=1)
    is_right = np.equal(probabilities.argmax(axis=1), classes)
    positions = np.clip(np.ceil(confidence * bins).astype(np.int64) - 1, 0, bins - 1)
    gaps: MeasureVector = np.bincount(positions, weights=is_right - confidence, minlength=bins)
    return Share(np.linalg.norm(gaps, ord=1) / len(classes))


def _validate_predictions(probabilities: Probabilities, classes: ClassVector) -> ClassCount:
    if (
        classes.ndim != 1
        or probabilities.ndim != classes.ndim + 1
        or len(probabilities) != len(classes)
    ):
        raise InvalidValueError("Expected one prediction per test flow")
    size = ClassCount(len(probabilities.T))
    if not np.issubdtype(classes.dtype, np.integer) or np.any((classes < 0) | (classes >= size)):
        raise InvalidValueError("Test labels must index prediction columns")
    totals = probabilities.sum(axis=1, dtype=np.float64)
    if not np.all((probabilities >= 0) & (probabilities <= 1)) or not np.all(
        np.abs(totals - 1) <= np.finfo(np.float32).eps
    ):
        raise InvalidValueError("Expected finite probabilities summing to one per flow")
    return size


def _validate_roles(roles: ClassRoles, size: ClassCount) -> None:
    indices = (roles.benign, *roles.critical)
    if not roles.critical or len(set(indices)) != len(indices) or max(indices) >= size:
        raise InvalidValueError("Invalid class roles for benign and critical traffic")


@step
def measure_detection(
    probabilities: Probabilities, classes: ClassVector, roles: ClassRoles
) -> DetectionQuality:
    size = _validate_predictions(probabilities, classes)
    _validate_roles(roles, size)
    predicted = probabilities.argmax(axis=1).astype(np.int64)
    confusions = count_confusions(classes, predicted, size)
    present = confusions.sum(axis=1)
    if not present.all():
        raise InvalidValueError("Every class needs test flows")
    recalls: MeasureVector = confusions.diagonal() / present
    called_benign: MeasureVector = confusions[:, roles.benign] / present
    benign = present.item(roles.benign)
    false_alarms = benign - confusions.item(roles.benign, roles.benign)
    return DetectionQuality(
        macro_f1=Share(np.mean(class_f1(confusions), dtype=np.float64)),
        benign_false_positive_rate=Share(false_alarms / benign),
        critical_recall=Share(np.mean([recalls.item(index) for index in roles.critical])),
        critical_called_benign=Share(
            np.mean([called_benign.item(index) for index in roles.critical])
        ),
        calibration_error=calibration_error(probabilities, classes),
    )
