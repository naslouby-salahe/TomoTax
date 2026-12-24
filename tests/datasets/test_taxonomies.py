import numpy as np
import pytest

from tests.support.raw_data import HOST_CLASSES
from tests.support.workspace import change_study
from tomotax.datasets.taxonomies import label_view, peer_views
from tomotax.types import ClassName, ConfigurationError, Dataset, ViewName

CLASSES = tuple(map(ClassName, HOST_CLASSES))


def test_every_class_belongs_to_one_group_of_each_view() -> None:
    views = peer_views(Dataset.TON_IOT, CLASSES)
    assert [view.name for view in views] == ["tactic", "vector", "malware", "distribution"]
    for view in views:
        np.testing.assert_array_equal(view.label_map.sum(axis=1), 1)
        assert view.label_map.any(axis=0).all()


@pytest.mark.parametrize(
    "groups",
    [
        {"normal": ["normal"]},
        {"all": [*HOST_CLASSES], "again": ["normal"]},
        {"all": [*HOST_CLASSES], "none": []},
        {"all": [*HOST_CLASSES, "unheard_of"]},
    ],
)
def test_a_view_that_does_not_place_each_class_once_is_rejected(groups: dict[str, str]) -> None:
    change_study("datasets", "ton_iot", "views", "malware", value=groups)
    with pytest.raises(ConfigurationError, match="malware"):
        label_view(Dataset.TON_IOT, ViewName("malware"), CLASSES)
