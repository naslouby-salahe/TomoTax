import numpy as np
import pytest

from tests.support.raw_data import HOST_CLASSES
from tomotax.core.code_statistics import code_statistics
from tomotax.datasets.taxonomies import peer_views, share_views, site_condition
from tomotax.types import ClassName, ConditionName, Dataset


@pytest.mark.parametrize(
    ("condition", "rank", "distance"),
    [
        ("two_views", 8, 0),
        ("two_views_four_peers", 8, 0),
        ("standard", 9, 0),
        ("four_views_six_peers", 9, 0),
        ("full_rank", 10, 2),
        ("unbalanced", 10, 1),
    ],
)
def test_more_views_raise_the_rank_and_more_peers_alone_do_not(
    condition: str, rank: int, distance: int
) -> None:
    chosen = site_condition(Dataset.TON_IOT, ConditionName(condition))
    classes = tuple(map(ClassName, HOST_CLASSES))
    views = share_views(peer_views(Dataset.TON_IOT, chosen.views, classes), chosen.peers)
    found = code_statistics([view.label_map for view in views], classes)
    assert (found.rank, found.smallest_distance) == (rank, distance)


def test_full_rank_maps_identify_every_class() -> None:
    first = np.eye(3)
    second = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    found = code_statistics([first, second], tuple(map(ClassName, "abcd"[: len(first)])))
    assert (found.rank, found.smallest_distance) == (3, 1)


def test_distinct_groups_do_not_imply_full_rank() -> None:
    first = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    second = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    found = code_statistics([first, second], tuple(map(ClassName, "abcd"[: len(first)])))
    assert (found.rank, found.smallest_distance) == (3, 1)
