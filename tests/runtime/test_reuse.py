import os

import numpy as np
import pytest

from tests.support.run_log import logged
from tests.support.workspace import runtime_text, write_runtime_config
from tomotax.paths import cached_arrays_path, cached_record_path
from tomotax.runtime.reuse import prune_cached_arrays, reuse, reuse_arrays
from tomotax.runtime.storage import fingerprint
from tomotax.types import ArrayName, CachedStage, FileDigest, FrozenRecord, LogEvent, Seed


class Inputs(FrozenRecord):
    seed: Seed


def _compute(seed: int, answer: int) -> Inputs:
    return reuse(
        CachedStage.OUTCOMES, Inputs(seed=Seed(seed)), Inputs, lambda: Inputs(seed=Seed(answer))
    )


def test_a_result_is_computed_once_for_each_input() -> None:
    assert _compute(1, 10).seed == 10
    assert _compute(1, 11).seed == 10
    assert _compute(2, 12).seed == 12


def test_a_damaged_result_is_logged_and_computed_again() -> None:
    _compute(1, 10)
    path = cached_record_path(CachedStage.OUTCOMES, fingerprint(Inputs(seed=Seed(1))))
    path.write_text("damaged", encoding="utf-8")
    assert _compute(1, 11).seed == 11
    assert len(logged(LogEvent.RESULT_UNREADABLE)) == 1


def test_a_failed_computation_leaves_nothing_behind() -> None:
    def fail() -> Inputs:
        raise RuntimeError

    inputs = Inputs(seed=Seed(1))
    with pytest.raises(RuntimeError):
        reuse(CachedStage.OUTCOMES, inputs, Inputs, fail)
    assert _compute(1, 3).seed == 3


def test_arrays_are_stored_once_and_rebuilt_when_damaged() -> None:
    inputs, name = Inputs(seed=Seed(5)), ArrayName("numbers")

    def ask(value: int) -> bytes:
        found = reuse_arrays(CachedStage.EVIDENCE, inputs, lambda: {name: np.array([value])})
        return found[name].tobytes()

    first = ask(1)
    assert ask(2) == first
    cached_arrays_path(CachedStage.EVIDENCE, fingerprint(inputs)).write_bytes(b"damaged")
    second = ask(3)
    assert second != first
    assert ask(4) == second
    assert len(logged(LogEvent.RESULT_UNREADABLE)) == 1


def test_the_oldest_arrays_are_removed_once_the_cache_is_full() -> None:
    write_runtime_config(runtime_text({"largest_cache_gib": 3000 / 2**30}))
    paths = [
        cached_arrays_path(CachedStage.EVIDENCE, FileDigest(f"{index:064d}")) for index in range(4)
    ]
    for age, path in enumerate(paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(1000))
        os.utime(path, (100 - age, 100 - age))
    prune_cached_arrays()
    assert [path.is_file() for path in paths] == [True, True, True, False]
