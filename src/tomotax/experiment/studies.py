from tomotax.config import study_config
from tomotax.datasets.sites import SiteLayout
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.experiment.peer_methods import WorkUnit
from tomotax.experiment.runs import complete_unit
from tomotax.runtime.logs import stage
from tomotax.types import ConfigurationError, Dataset, LabelCount, Method


def detection_units(dataset: Dataset | None, labels: LabelCount | None) -> tuple[WorkUnit, ...]:
    settings = study_config().experiments
    if labels is not None and labels not in settings.labels_per_class:
        raise ConfigurationError(f"{labels} labels per class are not part of the study")
    return tuple(
        WorkUnit(layout=SiteLayout(dataset=chosen, labels=count, seed=seed), method=method)
        for chosen in (tuple(Dataset) if dataset is None else (dataset,))
        for count in (settings.labels_per_class if labels is None else (labels,))
        for seed in settings.development_seeds
        for method in Method
    )


@stage
def run_detection(dataset: Dataset | None, labels: LabelCount | None) -> tuple[RunOutcome, ...]:
    return tuple(map(complete_unit, detection_units(dataset, labels)))
