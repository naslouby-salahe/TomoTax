import numpy as np
import pytest

from tests.support.raw_data import HOST_CLASSES
from tests.support.workspace import change_study
from tomotax.config import study_config
from tomotax.datasets.taxonomies import (
    label_view,
    peer_views,
    share_views,
    site_condition,
    usual_peers,
)
from tomotax.types import ClassName, ConditionName, ConfigurationError, Dataset, SiteCount, ViewName

CLASSES = tuple(map(ClassName, HOST_CLASSES))


def test_every_class_belongs_to_one_group_of_each_view() -> None:
    names = tuple(study_config().datasets[Dataset.TON_IOT].views)
    assert len(names) == 10
    for view in peer_views(Dataset.TON_IOT, names, CLASSES):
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


def test_more_peers_reuse_the_views_in_turn() -> None:
    names = study_config().datasets[Dataset.TON_IOT].peer_views
    views = peer_views(Dataset.TON_IOT, names, CLASSES)
    assert usual_peers(Dataset.TON_IOT) == len(views) == 4
    assert share_views(views, SiteCount(6)) == (*views, *views[:2])
    assert share_views(views, SiteCount(2)) == views[:2]


def test_a_condition_changes_only_what_it_names() -> None:
    standard, skewed, benign = (
        site_condition(Dataset.TON_IOT, ConditionName(name))
        for name in ("standard", "skewed_mix", "mostly_benign")
    )
    assert (standard.peers, standard.concentration, standard.benign_share) == (4, None, None)
    assert skewed == standard.model_copy(update={"concentration": 0.5})
    assert benign == standard.model_copy(update={"benign_share": 0.9})
    with pytest.raises(ConfigurationError, match="unheard_of"):
        site_condition(Dataset.TON_IOT, ConditionName("unheard_of"))


def test_devices_keep_their_own_flows_and_are_not_dealt_other_mixes() -> None:
    assert site_condition(Dataset.NBAIOT, ConditionName("standard")).peers == 6
    assert site_condition(Dataset.NBAIOT, ConditionName("devices_without_mirai")).peers == 8
    for name in ("skewed_mix", "mostly_benign"):
        with pytest.raises(ConfigurationError, match=name):
            site_condition(Dataset.NBAIOT, ConditionName(name))
