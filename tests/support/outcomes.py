from collections.abc import Sequence
from functools import cache

from tomotax.evaluation.metrics import (
    ConfidenceBin,
    DetectionEvidence,
    RunOutcome,
    measure_detection,
)
from tomotax.types import (
    BinCount,
    ClassIndex,
    ClassName,
    Condition,
    ConditionName,
    ConfidenceSum,
    Dataset,
    FileDigest,
    FlowCount,
    ItemCount,
    Kibibytes,
    LabelCount,
    Method,
    SampleIdentity,
    Seed,
    TestExclusions,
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


@cache
def synthetic_counts(score: float) -> DetectionEvidence:
    # Equal row and column totals make macro F1 the mean of the diagonal rates.
    correct = round(6000 * score)
    other = (correct - 1800) // 2
    if 0 <= other <= 1840 and correct == 1800 + 2 * other:
        rows = ((1800, 160, 40), (40, other, 1960 - other), (160, 1840 - other, other))
    else:
        hits = round(score * 2000)
        rows = ((hits, 2000 - hits, 0), (0, hits, 2000 - hits), (2000 - hits, 0, hits))
    full = ConfidenceBin(
        index=ItemCount(14),
        flows=FlowCount(6000),
        correct=FlowCount(sum(row[i] for i, row in enumerate(rows))),
        confidence_sum=ConfidenceSum(6000),
    )
    return DetectionEvidence(
        classes=tuple(map(ClassName, ("normal", "backdoor", "other"))),
        benign=ClassIndex(0),
        critical=(ClassIndex(1),),
        confusion=tuple(tuple(map(FlowCount, row)) for row in rows),
        bin_count=BinCount(15),
        bins=(full,),
    )


@cache
def outcome(seed: int, macro_f1: float, labels: int = 5) -> RunOutcome:
    evidence = synthetic_counts(macro_f1)
    return RunOutcome(
        evidence=evidence,
        sample=SAMPLE,
        score=None,
        test_exclusions=TestExclusions(
            training_overlap=FlowCount(0), repeated_input_class=FlowCount(0)
        ),
        dataset=Dataset.TON_IOT,
        labels=LabelCount(labels),
        condition=ConditionName(Condition.STANDARD),
        seed=Seed(seed),
        method=Method.LOCAL_TREES,
        detection=measure_detection(evidence),
        exchanged=Kibibytes(12),
        scaling=Kibibytes(0.5),
        pooling=Kibibytes(0),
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
