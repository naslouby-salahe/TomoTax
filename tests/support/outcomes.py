from tomotax.evaluation.metrics import DetectionQuality
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.types import (
    Condition,
    ConditionName,
    Dataset,
    Kibibytes,
    LabelCount,
    Method,
    Seed,
    Share,
)


def outcome(seed: int, macro_f1: float, labels: int = 5) -> RunOutcome:
    return RunOutcome(
        dataset=Dataset.TON_IOT,
        labels=LabelCount(labels),
        condition=ConditionName(Condition.STANDARD),
        seed=Seed(seed),
        method=Method.LOCAL_TREES,
        detection=DetectionQuality(
            macro_f1=Share(macro_f1),
            benign_false_positive_rate=Share(0.1),
            critical_recall=Share(0.9),
            critical_called_benign=Share(0.02),
            calibration_error=Share(0.05),
        ),
        exchanged=Kibibytes(12),
    )
