import pytest

from tests.support.raw_data import write_hosts
from tomotax.datasets.sites import SiteLayout
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.experiment import runs
from tomotax.experiment.peer_methods import WorkUnit
from tomotax.experiment.runs import complete_unit
from tomotax.types import Dataset, LabelCount, Method, Seed, SiteCount

UNIT = WorkUnit(
    layout=SiteLayout(
        dataset=Dataset.TON_IOT, labels=LabelCount(5), seed=Seed(0), peers=SiteCount(4)
    ),
    method=Method.LOCAL_TREES,
    attack=None,
)


def _refuse(unit: WorkUnit) -> RunOutcome:
    raise AssertionError(f"{unit} was computed again")


def test_a_finished_unit_is_read_from_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(60)
    first = complete_unit(UNIT)
    assert first.exchanged == 0
    assert 0 < first.detection.macro_f1 <= 1
    monkeypatch.setattr(runs, "compute_unit", _refuse)
    assert complete_unit(UNIT) == first


def test_new_raw_data_are_measured_again(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(60)
    complete_unit(UNIT)
    write_hosts(61)
    monkeypatch.setattr(runs, "compute_unit", _refuse)
    with pytest.raises(AssertionError, match="computed again"):
        complete_unit(UNIT)
