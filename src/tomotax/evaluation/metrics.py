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


@step
def measure_detection(
    probabilities: Probabilities, classes: ClassVector, roles: ClassRoles
) -> DetectionQuality:
    size = ClassCount(len(probabilities.T))
    predicted = probabilities.argmax(axis=1).astype(np.int64)
    confusions = count_confusions(classes, predicted, size)
    present = confusions.sum(axis=1)
    if not present.all():
        raise InvalidValueError("Every class needs test flows")
    recalls: MeasureVector = confusions.diagonal() / present
    called_benign: MeasureVector = confusions[:, roles.benign] / present
    return DetectionQuality(
        macro_f1=Share(np.mean(class_f1(confusions), dtype=np.float64)),
        benign_false_positive_rate=Share(1 - recalls.item(roles.benign)),
        critical_recall=Share(np.mean([recalls.item(index) for index in roles.critical])),
        critical_called_benign=Share(
            np.mean([called_benign.item(index) for index in roles.critical])
        ),
        calibration_error=calibration_error(probabilities, classes),
    )
