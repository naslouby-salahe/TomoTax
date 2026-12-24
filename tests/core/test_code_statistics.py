import numpy as np

from tests.support.raw_data import HOST_CLASSES
from tomotax.core.code_statistics import code_statistics
from tomotax.datasets.taxonomies import peer_views
from tomotax.types import ClassName, Dataset


def test_two_classes_with_the_same_groups_everywhere_cannot_be_told_apart() -> None:
    views = peer_views(Dataset.TON_IOT, tuple(map(ClassName, HOST_CLASSES)))
    found = code_statistics([view.label_map for view in views])
    assert (found.rank, found.smallest_distance) == (9, 0)


def test_full_rank_maps_identify_every_class() -> None:
    first = np.eye(3)
    second = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    found = code_statistics([first, second])
    assert (found.rank, found.smallest_distance) == (3, 1)


def test_distinct_groups_do_not_imply_full_rank() -> None:
    first = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    second = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    found = code_statistics([first, second])
    assert (found.rank, found.smallest_distance) == (3, 1)
