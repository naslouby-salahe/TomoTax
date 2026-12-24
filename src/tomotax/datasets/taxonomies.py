from dataclasses import dataclass

import numpy as np

from tomotax.config import study_config
from tomotax.types import (
    ClassName,
    ConfigurationError,
    Dataset,
    GroupName,
    LabelMap,
    ViewName,
)


@dataclass(frozen=True, slots=True)
class View:
    name: ViewName
    groups: tuple[GroupName, ...]
    label_map: LabelMap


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


def peer_views(dataset: Dataset, classes: tuple[ClassName, ...]) -> tuple[View, ...]:
    names = study_config().datasets[dataset].peer_views
    return tuple(label_view(dataset, name, classes) for name in names)
