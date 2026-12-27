import pytest

from tests.support.layouts import standard_layout
from tests.support.raw_data import write_hosts
from tests.support.workspace import runtime_text, write_runtime_config
from tomotax.datasets.sites import SiteDraw
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.experiment import runs
from tomotax.experiment.methods import PredictionBatch
from tomotax.experiment.runs import complete_group
from tomotax.experiment.units import WorkUnit
from tomotax.types import Method

UNIT = WorkUnit(
    layout=standard_layout(),
    method=Method.LOCAL_TREES,
    attack=None,
)


def _refuse(unit: WorkUnit, _draw: PredictionBatch) -> RunOutcome:
    raise AssertionError(f"{unit} was computed again")


def test_a_finished_unit_is_read_from_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(60)
    (first,) = complete_group((UNIT,))
    assert first.exchanged == first.pooling == 0
    assert first.total_payload() == first.scaling > 0
    assert 0 < first.detection.macro_f1 <= 1
    monkeypatch.setattr(runs, "compute_unit", _refuse)
    assert complete_group((UNIT,)) == (first,)


def test_new_raw_data_are_measured_again(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(60)
    complete_group((UNIT,))
    write_hosts(61)
    monkeypatch.setattr(runs, "compute_unit", _refuse)
    with pytest.raises(AssertionError, match="computed again"):
        complete_group((UNIT,))


def test_another_number_of_tree_threads_is_measured_again(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(60)
    complete_group((UNIT,))
    write_runtime_config(runtime_text({"cpu_threads": 2}))
    monkeypatch.setattr(runs, "compute_unit", _refuse)
    with pytest.raises(AssertionError, match="computed again"):
        complete_group((UNIT,))


def test_group_does_not_reuse_a_draw_after_the_source_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_hosts(60)
    compute = runs.compute_unit
    draws: list[SiteDraw] = []

    def replace_after_measurement(unit: WorkUnit, draw: PredictionBatch) -> RunOutcome:
        draws.append(draw.draw)
        result = compute(unit, draw)
        if len(draws) == 1:
            write_hosts(61)
        return result

    monkeypatch.setattr(runs, "compute_unit", replace_after_measurement)
    complete_group((UNIT, UNIT))
    assert draws[0] is not draws[1]
