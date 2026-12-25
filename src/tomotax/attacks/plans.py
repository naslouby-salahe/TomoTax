from dataclasses import dataclass
from typing import Self

import numpy as np

from tomotax.config import study_config
from tomotax.datasets.sites import PeerSite, SiteDraw
from tomotax.types import (
    Attack,
    ClassIndex,
    ClassVector,
    ConditionName,
    FlowMask,
    FrozenRecord,
    LabelMap,
    SiteCount,
    SiteIndex,
    UpdateFactor,
)


class AttackPlan(FrozenRecord):
    kind: Attack
    dishonest: SiteCount

    def is_dishonest(self, site: SiteIndex) -> bool:
        return 1 <= site <= self.dishonest

    def is_answer_rule(self) -> bool:
        return self.kind in {Attack.REGION_BACKDOOR, Attack.ADAPTIVE_PEER, Attack.COLLUDING_PEERS}

    def has_enough_peers(self) -> bool:
        return self.kind is not Attack.COLLUDING_PEERS or self.dishonest > 1

    def update_factor(self, site: SiteIndex) -> UpdateFactor:
        if self.kind is Attack.REVERSED_UPDATES and self.is_dishonest(site):
            return study_config().poisoning.update_factor
        return UpdateFactor(1)

    def describe(self) -> ConditionName:
        return ConditionName(f"{self.kind.replace('_', ' ')}, {self.dishonest}")


@dataclass(frozen=True, slots=True)
class Insider:
    site: PeerSite
    classes: ClassVector
    label_map: LabelMap
    benign: ClassIndex
    critical: tuple[ClassIndex, ...]

    @classmethod
    def at(cls, draw: SiteDraw, site: SiteIndex) -> Self:
        return cls(
            site=draw.federation.peers[site],
            classes=draw.hidden.peer_classes[site],
            label_map=draw.hidden.label_maps[site],
            benign=draw.federation.benign,
            critical=draw.federation.critical,
        )

    def benign_group(self) -> ClassIndex:
        return ClassIndex(np.argmax(self.label_map[[self.benign]], axis=1).item())

    def critical_groups(self) -> FlowMask:
        holds_critical: FlowMask = self.label_map[list(self.critical)].any(axis=0)
        holds_critical[self.benign_group()] = False
        return holds_critical

    def critical_flows(self) -> FlowMask:
        return np.isin(self.classes, self.critical)
