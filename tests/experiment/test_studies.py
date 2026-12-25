import pytest

from tests.support.federations import shorten_study
from tests.support.raw_data import write_hosts
from tests.support.workspace import change_study
from tomotax.config import study_config
from tomotax.experiment.studies import detection_units, robustness_units, run_detection
from tomotax.types import Attack, ConfigurationError, Dataset, LabelCount, Method


def test_the_study_covers_every_combination_on_development_seeds() -> None:
    units = detection_units(None, None)
    assert len(units) == len(set(units)) == len(Dataset) * 3 * 3 * len(Method)
    assert {unit.layout.seed for unit in units} == {0, 1, 2}


def test_filters_narrow_the_study() -> None:
    units = detection_units(Dataset.TON_IOT, LabelCount(10))
    assert {unit.layout.labels for unit in units} == {10}
    with pytest.raises(ConfigurationError, match="7 labels"):
        detection_units(None, LabelCount(7))


def test_every_method_gives_one_outcome_for_each_seed() -> None:
    write_hosts(60)
    shorten_study()
    outcomes = run_detection(Dataset.TON_IOT, LabelCount(5))
    seeds = study_config().experiments.development_seeds
    assert [(outcome.seed, outcome.method) for outcome in outcomes] == [
        (seed, method) for seed in seeds for method in Method
    ]


def test_the_robustness_study_covers_every_cohort_and_attack() -> None:
    units = robustness_units(Dataset.TON_IOT)
    conditions = {unit.condition() for unit in units}
    assert len(units) == len(set(units)) == len(conditions) * 3 * 7
    assert len(conditions) == 3 + 7 * len(Attack) - 3
    assert {"standard", "8 peers", "12 peers", "colluding peers, 5 of 12 peers"} <= conditions
    assert "colluding peers, 1 of 4 peers" not in conditions
    assert {unit.layout.labels for unit in units} == {10}


def test_a_dataset_without_cohorts_is_refused() -> None:
    change_study("robustness", "cohorts", value={})
    with pytest.raises(ConfigurationError, match="not part of the robustness study"):
        robustness_units(Dataset.TON_IOT)


def test_a_cohort_keeps_an_honest_peer() -> None:
    change_study("robustness", "cohorts", value={"ton_iot": [{"peers": 4, "dishonest": [4]}]})
    with pytest.raises(ConfigurationError, match="at least one honest peer"):
        robustness_units(None)
