from collections.abc import Sequence

from tomotax.attacks.plans import AttackPlan
from tomotax.config import study_config
from tomotax.datasets.sites import SiteLayout
from tomotax.datasets.taxonomies import usual_peers
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.experiment.peer_methods import WorkUnit
from tomotax.experiment.runs import complete_unit
from tomotax.runtime.logs import stage
from tomotax.types import Attack, ConfigurationError, Dataset, LabelCount, Method, SiteCount


def detection_units(dataset: Dataset | None, labels: LabelCount | None) -> tuple[WorkUnit, ...]:
    settings = study_config().experiments
    if labels is not None and labels not in settings.labels_per_class:
        raise ConfigurationError(f"{labels} labels per class are not part of the study")
    return tuple(
        WorkUnit(
            layout=SiteLayout(dataset=chosen, labels=count, seed=seed, peers=usual_peers(chosen)),
            method=method,
            attack=None,
        )
        for chosen in (tuple(Dataset) if dataset is None else (dataset,))
        for count in (settings.labels_per_class if labels is None else (labels,))
        for seed in settings.development_seeds
        for method in Method
    )


@stage
def run_detection(dataset: Dataset | None, labels: LabelCount | None) -> tuple[RunOutcome, ...]:
    return tuple(map(complete_unit, detection_units(dataset, labels)))


def attack_plans(dishonest: Sequence[SiteCount]) -> tuple[AttackPlan | None, ...]:
    plans = [AttackPlan(kind=kind, dishonest=count) for count in dishonest for kind in Attack]
    return (None, *(plan for plan in plans if plan.has_enough_peers()))


def robustness_units(dataset: Dataset | None) -> tuple[WorkUnit, ...]:
    settings = study_config().robustness
    if dataset is not None and dataset not in settings.cohorts:
        raise ConfigurationError(f"{dataset} is not part of the robustness study")
    return tuple(
        WorkUnit(
            layout=SiteLayout(
                dataset=chosen, labels=settings.labels_per_class, seed=seed, peers=cohort.peers
            ),
            method=method,
            attack=plan,
        )
        for chosen in (tuple(settings.cohorts) if dataset is None else (dataset,))
        for cohort in settings.cohorts[chosen]
        for plan in attack_plans(cohort.dishonest)
        for seed in study_config().experiments.development_seeds
        for method in settings.methods
    )


@stage
def run_robustness(dataset: Dataset | None) -> tuple[RunOutcome, ...]:
    return tuple(map(complete_unit, robustness_units(dataset)))
