from collections.abc import Sequence

from tomotax.evaluation.metrics import DetectionQuality
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.types import (
    Condition,
    ConditionName,
    Dataset,
    FileDigest,
    Kibibytes,
    LabelCount,
    Method,
    SampleIdentity,
    Seed,
    Share,
)

SAMPLE = SampleIdentity(data=FileDigest("a" * 64), partition=FileDigest("b" * 64))


def scored(
    method: Method, scores: Sequence[float], labels: int = 5, condition: str = Condition.STANDARD
) -> list[RunOutcome]:
    return [
        outcome(seed, score, labels).model_copy(
            update={"method": method, "condition": ConditionName(condition)}
        )
        for seed, score in enumerate(scores)
    ]


def outcome(seed: int, macro_f1: float, labels: int = 5) -> RunOutcome:
    return RunOutcome(
        sample=SAMPLE,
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


COMPARED = (Method.TOMOTAX, Method.INFORMATIVE_WEIGHTS, Method.NO_DEFENSE, Method.STACKING)
ATTACKED = "random labels, 1 of 4 peers"


def small_study(conditions: Sequence[str] = (Condition.STANDARD,)) -> list[RunOutcome]:
    return [
        item
        for labels in (5, 10)
        for condition in conditions
        for rank, method in enumerate(COMPARED)
        for item in scored(method, [0.7 - rank / 50, 0.8 - rank / 100], labels, condition)
    ]
