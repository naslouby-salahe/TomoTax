from collections.abc import Sequence

from tomotax.evaluation.outcomes import RunOutcome
from tomotax.experiment.deployment import Deployment
from tomotax.reporting.records import StudyScope, record_deployments, record_study
from tomotax.types import (
    Dataset,
    Kibibytes,
    LabelCount,
    LatencyMicroseconds,
    ProcessorName,
    Study,
)


def store(study: Study, outcomes: Sequence[RunOutcome]) -> None:
    record_study(StudyScope(study=study, dataset=None, labels=None), outcomes)


def some_deployments() -> tuple[Deployment, ...]:
    return (
        Deployment(
            dataset=Dataset.TON_IOT,
            labels=LabelCount(5),
            model_size=Kibibytes(3100),
            single_flow=LatencyMicroseconds(150),
            batched_flow=LatencyMicroseconds(20),
            processor=ProcessorName("Small Chip"),
        ),
    )


def store_deployments() -> None:
    record_deployments(some_deployments())
