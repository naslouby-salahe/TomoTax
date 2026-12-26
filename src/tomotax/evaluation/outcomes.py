import re
from collections.abc import Mapping
from typing import Self

from pydantic import model_validator

from tomotax.evaluation.metrics import DetectionEvidence, DetectionQuality, measure_detection
from tomotax.types import (
    ConditionName,
    ConditionPattern,
    Dataset,
    FrozenRecord,
    InvalidValueError,
    Kibibytes,
    LabelCount,
    Measure,
    Method,
    SampleIdentity,
    Seed,
    Share,
    SiteCount,
)


class RunOutcome(FrozenRecord):
    sample: SampleIdentity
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
