import pytest

from tests.support.federations import shorten_training
from tests.support.raw_data import write_hosts
from tomotax.config import study_config
from tomotax.experiment.studies import detection_units, run_detection
from tomotax.types import ConfigurationError, Dataset, LabelCount, Method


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
    shorten_training(rounds=1)
    outcomes = run_detection(Dataset.TON_IOT, LabelCount(5))
    seeds = study_config().experiments.development_seeds
    assert [(outcome.seed, outcome.method) for outcome in outcomes] == [
        (seed, method) for seed in seeds for method in Method
    ]
