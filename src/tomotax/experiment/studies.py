from collections.abc import Sequence

from tomotax.attacks.plans import AttackPlan
from tomotax.config import study_config
from tomotax.datasets.sites import SiteLayout, site_layout
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.experiment.runs import complete_units
from tomotax.experiment.units import WorkUnit
from tomotax.runtime.logs import stage
from tomotax.types import (
    Attack,
    Condition,
    ConditionName,
    ConfigurationError,
    Dataset,
    LabelCount,
    SiteCount,
    Study,
)


def _selected[Choice: (Dataset, LabelCount)](
    study: Study, available: tuple[Choice, ...], chosen: Choice | None
) -> tuple[Choice, ...]:
    if chosen is None:
        return available
    if chosen not in available:
        raise ConfigurationError(f"The {study} study does not cover {chosen}")
    return (chosen,)


def study_layouts(
    study: Study, dataset: Dataset | None, labels: LabelCount | None
) -> tuple[SiteLayout, ...]:
    settings = study_config().studies[study]
    datasets, counts = tuple(settings.conditions), settings.labels_per_class
    return tuple(
        site_layout(chosen, condition, count, seed)
        for chosen in _selected(study, datasets, dataset)
        for condition in settings.conditions[chosen]
        for count in _selected(study, counts, labels)
        for seed in study_config().experiments.chosen_seeds()
    )


def study_units(
    study: Study, dataset: Dataset | None, labels: LabelCount | None
) -> tuple[WorkUnit, ...]:
    return tuple(
        WorkUnit(layout=layout, method=method, attack=None)
        for layout in study_layouts(study, dataset, labels)
        for method in study_config().studies[study].methods
    )


@stage
def run_study(
    study: Study, dataset: Dataset | None, labels: LabelCount | None
) -> tuple[RunOutcome, ...]:
    return complete_units(study_units(study, dataset, labels), study)


def attack_plans(dishonest: Sequence[SiteCount]) -> tuple[AttackPlan | None, ...]:
    plans = [AttackPlan(kind=kind, dishonest=count) for count in dishonest for kind in Attack]
    return (None, *(plan for plan in plans if plan.has_enough_peers()))


def robustness_units(dataset: Dataset | None) -> tuple[WorkUnit, ...]:
    settings = study_config().robustness
    return tuple(
        WorkUnit(
            layout=SiteLayout(
                dataset=chosen,
                condition=ConditionName(Condition.STANDARD),
                peers=cohort.peers,
                labels=labels,
                seed=seed,
            ),
            method=method,
            attack=plan,
        )
        for chosen in _selected(Study.ROBUSTNESS, tuple(settings.cohorts), dataset)
        for cohort in settings.cohorts[chosen]
        for labels in settings.labels_per_class
        for plan in attack_plans(cohort.dishonest)
        for seed in study_config().experiments.chosen_seeds()
        for method in settings.methods
    )


@stage
def run_robustness(dataset: Dataset | None) -> tuple[RunOutcome, ...]:
    return complete_units(robustness_units(dataset), Study.ROBUSTNESS)
