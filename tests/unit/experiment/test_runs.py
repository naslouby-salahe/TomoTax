import pytest

from tests.support.layouts import standard_layout
from tests.support.raw_data import write_hosts
from tests.support.workspace import change_runtime, change_study
from tomotax.datasets.sites import SiteDraw
from tomotax.evaluation.metrics import RunOutcome
from tomotax.experiment import runs
from tomotax.experiment.methods import PredictionBatch
from tomotax.experiment.runs import complete_group
from tomotax.experiment.units import WorkUnit
from tomotax.paths import cached_record_path, score_archive_path
from tomotax.runtime.storage import fingerprint, write_record
from tomotax.types import CachedStage, FileDigest, Method, Seed

UNIT = WorkUnit(
    layout=standard_layout(),
    method=Method.LOCAL_TREES,
    attack=None,
)


def _refuse(unit: WorkUnit, _draw: PredictionBatch, _key: FileDigest) -> RunOutcome:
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
    change_runtime("cpu_threads", value=2)
    monkeypatch.setattr(runs, "compute_unit", _refuse)
    with pytest.raises(AssertionError, match="computed again"):
        complete_group((UNIT,))


def test_group_does_not_reuse_a_draw_after_the_source_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_hosts(60)
    compute = runs.compute_unit
    draws: list[SiteDraw] = []

    def replace_after_measurement(
        unit: WorkUnit, draw: PredictionBatch, key: FileDigest
    ) -> RunOutcome:
        draws.append(draw.draw)
        result = compute(unit, draw, key)
        if len(draws) == 1:
            write_hosts(61)
        return result

    monkeypatch.setattr(runs, "compute_unit", replace_after_measurement)
    complete_group((UNIT, UNIT))
    assert draws[0] is not draws[1]


def _record_computations(monkeypatch: pytest.MonkeyPatch) -> list[WorkUnit]:
    calls: list[WorkUnit] = []
    compute = runs.compute_unit

    def measured(unit: WorkUnit, draw: PredictionBatch, key: FileDigest) -> RunOutcome:
        calls.append(unit)
        return compute(unit, draw, key)

    monkeypatch.setattr(runs, "compute_unit", measured)
    return calls


def test_missing_score_archive_recomputes_only_its_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(60)
    change_study("trees", "local", "rounds", value=5)
    (first,) = complete_group((UNIT,))
    assert first.score is not None
    score_archive_path(first.score.content).unlink()
    calls = _record_computations(monkeypatch)
    (second,) = complete_group((UNIT,))
    assert calls == [UNIT]
    assert second.score is not None
    assert score_archive_path(second.score.content).is_file()
    assert second.detection == first.detection


def test_cached_outcome_with_wrong_unit_identity_is_recomputed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_hosts(60)
    change_study("trees", "local", "rounds", value=5)
    (first,) = complete_group((UNIT,))
    key = fingerprint(runs.unit_inputs(UNIT))
    path = cached_record_path(CachedStage.OUTCOMES, key)
    write_record(path, first.model_copy(update={"seed": Seed(99)}))
    calls = _record_computations(monkeypatch)
    (second,) = complete_group((UNIT,))
    assert calls == [UNIT]
    assert second.seed == UNIT.layout.seed
