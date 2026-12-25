from collections.abc import Mapping

from tomotax.evaluation.metrics import DetectionQuality
from tomotax.types import (
    ConditionName,
    Dataset,
    FrozenRecord,
    Kibibytes,
    LabelCount,
    Measure,
    Method,
    Seed,
    Share,
)


class RunOutcome(FrozenRecord):
    dataset: Dataset
    labels: LabelCount
    condition: ConditionName
    seed: Seed
    method: Method
    detection: DetectionQuality
    exchanged: Kibibytes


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
