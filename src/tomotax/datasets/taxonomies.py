from dataclasses import dataclass
from itertools import cycle, islice

import numpy as np

from tomotax.config import DeviceDatasetSettings, Taxonomy, study_config
from tomotax.types import (
    ClassName,
    Concentration,
    ConditionName,
    ConfigurationError,
    Dataset,
    FrozenRecord,
    GroupName,
    LabelMap,
    Share,
    SiteCount,
    ViewName,
)


@dataclass(frozen=True, slots=True)
class View:
    name: ViewName
    groups: tuple[GroupName, ...]
    label_map: LabelMap


class SiteCondition(FrozenRecord):
    views: tuple[ViewName, ...]
    peers: SiteCount
    concentration: Concentration | None
    benign_share: Share | None


def site_condition(dataset: Dataset, name: ConditionName) -> SiteCondition:
    settings = study_config().conditions
    if name not in study_config().known_conditions(dataset):
        raise ConfigurationError(f"{name} is not a condition of {dataset}")
    usual = study_config().datasets[dataset].peer_views
    standard = Taxonomy(views=usual, peers=usual_peers(dataset))
    taxonomy = settings.taxonomies.get(name, {}).get(dataset, standard)
    return SiteCondition(
        views=taxonomy.views,
        peers=taxonomy.peers,
        concentration=settings.concentrations.get(name),
        benign_share=settings.benign_shares.get(name),
    )


def label_view(dataset: Dataset, name: ViewName, classes: tuple[ClassName, ...]) -> View:
    members = study_config().datasets[dataset].views[name]
    groups = tuple(sorted(members))
    label_map = np.array(
        [[class_name in members[group] for group in groups] for class_name in classes],
        dtype=np.float64,
    )
    listed = sorted(item for group in groups for item in members[group])
    if listed != sorted(classes) or not label_map.any(axis=0).all():
        raise ConfigurationError(f"View {name} of {dataset} must place each of {classes} once")
    return View(name, groups, label_map)


def peer_views(
    dataset: Dataset, names: tuple[ViewName, ...], classes: tuple[ClassName, ...]
) -> tuple[View, ...]:
    return tuple(label_view(dataset, name, classes) for name in names)


def usual_peers(dataset: Dataset) -> SiteCount:
    settings = study_config().datasets[dataset]
    if isinstance(settings, DeviceDatasetSettings):
        return SiteCount(len(settings.recipients) - 1)
    return SiteCount(len(settings.peer_views))


def share_views(views: tuple[View, ...], peers: SiteCount) -> tuple[View, ...]:
    return tuple(islice(cycle(views), peers))
