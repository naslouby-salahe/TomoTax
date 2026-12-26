from collections.abc import Sequence

from tests.support.outcomes import COMPARED, SAMPLE, outcome, synthetic_counts
from tests.support.workspace import change_study_many
from tomotax.config import study_config
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.experiment.deployment import Deployment
from tomotax.experiment.studies import robustness_units, study_units
from tomotax.reporting.records import StudyScope, record_deployments, record_study
from tomotax.types import (
    Dataset,
    Kibibytes,
    LatencyMicroseconds,
    ProcessorName,
    Study,
)


def store(study: Study, outcomes: Sequence[RunOutcome]) -> None:
    record_study(StudyScope(study=study, dataset=None, labels=None), outcomes)


def some_deployments() -> tuple[Deployment, ...]:
    return tuple(
        Deployment(
            sample=SAMPLE,
            support=synthetic_counts(0.5).support(),
            dataset=dataset,
            labels=labels,
            model_size=Kibibytes(3100),
            single_flow=LatencyMicroseconds(150),
            batched_flow=LatencyMicroseconds(20),
            processor=ProcessorName("Small Chip"),
        )
        for dataset in Dataset
        for labels in study_config().experiments.labels_per_class
    )


def store_deployments() -> None:
    record_deployments(some_deployments())


def planned_outcomes(study: Study) -> list[RunOutcome]:
    units = robustness_units(None) if study is Study.ROBUSTNESS else study_units(study, None, None)
    return [
        outcome(unit.layout.seed, 0.5 + 0.01 * unit.layout.seed, unit.layout.labels).model_copy(
            update={
                "dataset": unit.layout.dataset,
                "condition": unit.condition(),
                "method": unit.method,
            }
        )
        for unit in units
    ]


def reporting_plan() -> None:
    methods = [str(method) for method in COMPARED]
    change_study_many(
        {
            ("experiments", "seeds", "development"): [0, 1],
            ("studies", "detection", "conditions"): {"ton_iot": ["standard"]},
            ("studies", "detection", "labels_per_class"): [5, 10],
            ("studies", "detection", "methods"): methods,
            ("robustness", "methods"): methods,
            ("robustness", "labels_per_class"): [5],
            ("robustness", "cohorts"): {
                "ton_iot": [
                    {"peers": 4, "dishonest": [1]},
                    {"peers": 8, "dishonest": [1]},
                ]
            },
            ("statistics", "resamples"): 10,
        }
    )
