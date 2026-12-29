import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
from pydantic import model_validator

from tomotax.config import study_config
from tomotax.runtime.logs import step
from tomotax.types import (
    BinCount,
    ClassCount,
    ClassIndex,
    ClassName,
    ClassVector,
    ConditionName,
    ConditionPattern,
    ConfidenceSum,
    ConfusionCounts,
    Dataset,
    FlowCount,
    FrozenRecord,
    InvalidValueError,
    ItemCount,
    Kibibytes,
    LabelCount,
    Measure,
    MeasureVector,
    Method,
    Probabilities,
    SampleIdentity,
    ScoreReference,
    Seed,
    Share,
    SiteCount,
    TestExclusions,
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


class ConfidenceBin(FrozenRecord):
    index: ItemCount
    flows: FlowCount
    correct: FlowCount
    confidence_sum: ConfidenceSum

    def validate_bounds(self, count: BinCount) -> None:
        lower = self.index * self.flows / count
        upper = (self.index + 1) * self.flows / count
        tolerance = self.flows * np.finfo(np.float64).eps * self.flows
        if (
            not self.flows
            or self.correct > self.flows
            or not lower - tolerance <= self.confidence_sum <= upper + tolerance
        ):
            raise InvalidValueError("Invalid calibration bin totals")


class ClassSupport(FrozenRecord):
    classes: tuple[ClassName, ...]
    benign: ClassIndex
    critical: tuple[ClassIndex, ...]
    totals: tuple[FlowCount, ...]


class DetectionEvidence(FrozenRecord):
    classes: tuple[ClassName, ...]
    benign: ClassIndex
    critical: tuple[ClassIndex, ...]
    confusion: tuple[tuple[FlowCount, ...], ...]
    bin_count: BinCount
    bins: tuple[ConfidenceBin, ...]

    def support(self) -> ClassSupport:
        return ClassSupport(
            classes=self.classes,
            benign=self.benign,
            critical=self.critical,
            totals=tuple(FlowCount(sum(row)) for row in self.confusion),
        )


def _confidence_bins(
    probabilities: Probabilities, classes: ClassVector, predicted: ClassVector
) -> tuple[ConfidenceBin, ...]:
    bins = study_config().experiments.confidence_bins
    confidence = probabilities.max(axis=1)
    positions = np.clip(np.ceil(confidence * bins).astype(np.int64) - 1, 0, bins - 1)
    totals = np.bincount(positions, minlength=bins)
    correct = np.bincount(positions[predicted == classes], minlength=bins)
    sums = np.bincount(positions, weights=confidence, minlength=bins)
    return tuple(
        ConfidenceBin(
            index=ItemCount(i),
            flows=FlowCount(totals.item(i)),
            correct=FlowCount(correct.item(i)),
            confidence_sum=ConfidenceSum(sums.item(i)),
        )
        for i in range(bins)
        if totals[i]
    )


def calibration_error(bins: Sequence[ConfidenceBin]) -> Share:
    gaps = math.fsum(abs(item.correct - item.confidence_sum) for item in bins)
    return Share(gaps / sum(item.flows for item in bins))


def validate_predictions(probabilities: Probabilities, classes: ClassVector) -> ClassCount:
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
def collect_evidence(
    probabilities: Probabilities,
    classes: ClassVector,
    roles: ClassRoles,
    names: tuple[ClassName, ...],
) -> DetectionEvidence:
    size = validate_predictions(probabilities, classes)
    _validate_roles(roles, size)
    predicted = probabilities.argmax(axis=1).astype(np.int64)
    confusions = count_confusions(classes, predicted, size)
    return DetectionEvidence(
        classes=names,
        benign=roles.benign,
        critical=tuple(roles.critical),
        confusion=tuple(
            tuple(FlowCount(confusions.item(i, j)) for j in range(size)) for i in range(size)
        ),
        bin_count=study_config().experiments.confidence_bins,
        bins=_confidence_bins(probabilities, classes, predicted),
    )


def _check_bins(evidence: DetectionEvidence, counts: ConfusionCounts) -> None:
    bins = evidence.bins
    if (
        sum(item.flows for item in bins) != counts.sum()
        or sum(item.correct for item in bins) != counts.trace()
    ):
        raise InvalidValueError("Calibration and confusion totals disagree")
    indices = [item.index for item in bins]
    if indices != sorted(set(indices)) or any(i >= evidence.bin_count for i in indices):
        raise InvalidValueError("Invalid calibration bin order")
    for item in bins:
        item.validate_bounds(evidence.bin_count)


def measure_detection(evidence: DetectionEvidence) -> DetectionQuality:
    size = ClassCount(len(evidence.classes))
    roles = ClassRoles(evidence.benign, evidence.critical)
    _validate_roles(roles, size)
    if (
        len(set(evidence.classes)) != size
        or len(evidence.confusion) != size
        or any(len(row) != size for row in evidence.confusion)
    ):
        raise InvalidValueError("Confusion matrix needs one row and column per unique class")
    confusions = np.asarray(evidence.confusion, dtype=np.int64)
    _check_bins(evidence, confusions)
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
        calibration_error=calibration_error(evidence.bins),
    )


class RunOutcome(FrozenRecord):
    sample: SampleIdentity
    score: ScoreReference | None
    test_exclusions: TestExclusions
    dataset: Dataset
    labels: LabelCount
    condition: ConditionName
    seed: Seed
    method: Method
    evidence: DetectionEvidence
    detection: DetectionQuality
    exchanged: Kibibytes
    scaling: Kibibytes
    pooling: Kibibytes

    def total_payload(self) -> Kibibytes:
        return Kibibytes(self.exchanged + self.scaling + self.pooling)

    @model_validator(mode="after")
    def verify_metrics(self) -> Self:
        if measure_detection(self.evidence) != self.detection:
            raise InvalidValueError("Detection metrics disagree with stored counts")
        return self


class AttackedCohort(FrozenRecord):
    attack: ConditionName
    dishonest: SiteCount
    peers: SiteCount

    def dishonest_share(self) -> Share:
        return Share(self.dishonest / self.peers)


def attacked_cohort(condition: ConditionName) -> AttackedCohort | None:
    found = re.fullmatch(ConditionPattern.ATTACKED, condition)
    return None if found is None else AttackedCohort.model_validate_strings(found.groupdict())


def measured(outcome: RunOutcome) -> Mapping[Measure, Share | Kibibytes]:
    detection = outcome.detection
    return {
        Measure.MACRO_F1: detection.macro_f1,
        Measure.BENIGN_FALSE_POSITIVE_RATE: detection.benign_false_positive_rate,
        Measure.CRITICAL_RECALL: detection.critical_recall,
        Measure.CRITICAL_CALLED_BENIGN: detection.critical_called_benign,
        Measure.CALIBRATION_ERROR: detection.calibration_error,
        Measure.EXCHANGED_KIBIBYTES: outcome.exchanged,
    }
