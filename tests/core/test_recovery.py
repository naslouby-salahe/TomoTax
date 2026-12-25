import numpy as np
import pytest

from tests.support.peers import FIRST_SPLIT, SECOND_SPLIT, view_of
from tests.support.workspace import change_study
from tomotax.core.fusion import PeerView, fuse
from tomotax.core.recovery import count_recoverable_classes, is_recovery_unique, recovery_gap
from tomotax.types import ClassShares, PriorWeight, Probabilities

EVEN = np.ones(3)
SHIFT = np.array([0.4, 1.0, 2.5])
TRUTH = np.array([0.5, 0.3, 0.2])
STARTS = np.array([[0.6, 0.2, 0.2], [0.1, 0.1, 0.8]])


def _solutions(views: tuple[PeerView, ...], strength: float = 1e-8) -> Probabilities:
    change_study("fusion", "iterations", value=4000)
    return fuse(STARTS, views, PriorWeight(strength))


@pytest.mark.parametrize("shift", [EVEN, SHIFT])
def test_the_solver_finds_the_truth_when_recovery_is_unique(shift: ClassShares) -> None:
    maps, shifts = (FIRST_SPLIT, SECOND_SPLIT), (shift, shift)
    assert is_recovery_unique(maps, shifts, TRUTH)
    truth = np.tile(TRUTH, (2, 1))
    found = _solutions(tuple(view_of(truth, label_map, shift) for label_map in maps))
    np.testing.assert_allclose(found, truth, atol=5e-3)


def test_the_solver_depends_on_its_start_when_the_rank_is_too_low() -> None:
    assert not is_recovery_unique((FIRST_SPLIT,), (EVEN,), TRUTH)
    assert recovery_gap((FIRST_SPLIT,), (EVEN,), TRUTH) == pytest.approx(0.3)
    found = _solutions((view_of(np.tile(TRUTH, (2, 1)), FIRST_SPLIT),))
    np.testing.assert_allclose(found[:, 0], 0.5, atol=5e-3)
    assert not np.allclose(found[:1], found[1:], atol=0.05)


def test_full_rank_is_not_enough_when_every_peer_lacks_the_same_class() -> None:
    label_map, missing = np.eye(3) * 0.94 + 0.02, np.array([1.0, 1.0, 0.0])
    truth = np.array([0.5, 0.5, 0.0])
    assert np.linalg.matrix_rank(label_map) == 3
    assert is_recovery_unique((label_map,), (EVEN,), truth)
    assert not is_recovery_unique((label_map,), (missing,), truth)
    assert recovery_gap((label_map,), (missing,), truth) == pytest.approx(1)
    found = _solutions((view_of(np.tile(truth, (2, 1)), label_map, missing),), strength=0.01)
    assert not np.allclose(found[:1], found[1:], atol=0.3)


def test_one_peer_that_knows_the_missing_class_restores_recovery() -> None:
    label_map, missing = np.eye(3), np.array([1.0, 1.0, 0.0])
    assert is_recovery_unique((label_map, label_map), (missing, EVEN), TRUTH)
    assert count_recoverable_classes((label_map,), (missing,)) == 0
    assert count_recoverable_classes((label_map, label_map), (missing, EVEN)) == 3


def test_classes_can_be_recoverable_although_mixtures_are_not() -> None:
    first = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    second = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    maps, shifts = (first, second), (np.ones(4), np.ones(4))
    assert count_recoverable_classes(maps, shifts) == 4
    assert recovery_gap(maps, shifts, np.full(4, 0.25)) == pytest.approx(0.25)
