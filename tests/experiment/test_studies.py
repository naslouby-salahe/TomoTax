import pytest

from tests.support.federations import shorten_study
from tests.support.raw_data import write_hosts
from tests.support.workspace import change_study
from tomotax.config import study_config
from tomotax.experiment.studies import robustness_units, run_study, study_layouts, study_units
from tomotax.types import Attack, ConfigurationError, Dataset, LabelCount, Method, Study


@pytest.mark.parametrize("study", sorted(set(Study) - {Study.ROBUSTNESS}))
def test_a_study_covers_every_combination_it_names(study: Study) -> None:
    units, settings = study_units(study, None, None), study_config().studies[study]
    cells = sum(map(len, settings.conditions.values())) * len(settings.labels_per_class)
    assert len(units) == len(set(units)) == cells * 3 * len(settings.methods)
    assert {unit.layout.seed for unit in units} == {0, 1, 2}
    assert {Method.TOMOTAX, Method.NO_DEFENSE, Method.INFORMATIVE_WEIGHTS} <= set(settings.methods)


def test_the_detection_study_runs_on_every_dataset() -> None:
    assert set(study_config().studies[Study.DETECTION].conditions) == set(Dataset)


def test_the_label_shift_study_compares_the_requested_methods() -> None:
    assert set(study_config().studies[Study.LABEL_SHIFT].methods) >= {
        Method.WITH_LABEL_SHIFT,
        Method.STACKING,
        Method.STACKING_DISTILLED,
        Method.PRODUCT_OF_EXPERTS,
        Method.DECLARED_LABEL_MAPS,
    }


def test_the_condition_of_a_unit_names_its_sites() -> None:
    units = study_units(Study.TAXONOMIES, None, None)
    peers = {unit.condition(): unit.layout.peers for unit in units}
    assert peers == {
        "two_views": 2,
        "two_views_four_peers": 4,
        "standard": 4,
        "four_views_six_peers": 6,
        "full_rank": 6,
        "unbalanced": 4,
    }


def test_filters_narrow_the_study() -> None:
    layouts = study_layouts(Study.DETECTION, Dataset.TON_IOT, LabelCount(10))
    assert {layout.labels for layout in layouts} == {10}
    with pytest.raises(ConfigurationError, match="does not cover 7"):
        study_layouts(Study.DETECTION, None, LabelCount(7))
    change_study("studies", "prevalence", "conditions", value={})
    with pytest.raises(ConfigurationError, match="prevalence study does not cover ton_iot"):
        study_layouts(Study.PREVALENCE, Dataset.TON_IOT, None)


def test_every_method_gives_one_outcome_for_each_seed() -> None:
    write_hosts(60)
    shorten_study()
    outcomes = run_study(Study.DETECTION, Dataset.TON_IOT, LabelCount(5))
    settings = study_config().studies[Study.DETECTION]
    assert [(outcome.seed, outcome.method) for outcome in outcomes] == [
        (seed, method) for seed in settings.development_seeds for method in settings.methods
    ]


def test_the_robustness_study_covers_every_cohort_and_attack() -> None:
    units = robustness_units(Dataset.TON_IOT)
    conditions = {unit.condition() for unit in units}
    assert (
        len(units)
        == len(set(units))
        == len(conditions) * 3 * 3 * len(study_config().robustness.methods)
    )
    assert len(conditions) == 3 + 7 * len(Attack) - 3
    assert {"standard", "8 peers", "12 peers", "colluding peers, 5 of 12 peers"} <= conditions
    assert "colluding peers, 1 of 4 peers" not in conditions
    assert {unit.layout.labels for unit in units} == {5, 10, 20}


def test_a_dataset_without_cohorts_is_refused() -> None:
    change_study("robustness", "cohorts", value={})
    with pytest.raises(ConfigurationError, match="robustness study does not cover ton_iot"):
        robustness_units(Dataset.TON_IOT)


def test_a_cohort_keeps_an_honest_peer() -> None:
    change_study("robustness", "cohorts", value={"ton_iot": [{"peers": 4, "dishonest": [4]}]})
    with pytest.raises(ConfigurationError, match="at least one honest peer"):
        robustness_units(None)
