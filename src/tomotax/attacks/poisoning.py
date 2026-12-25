from dataclasses import replace

import numpy as np

from tomotax.attacks.plans import AttackPlan, Insider
from tomotax.config import study_config
from tomotax.datasets.sites import PeerSite, SiteDraw
from tomotax.runtime.logs import step
from tomotax.runtime.randomness import random_generator
from tomotax.types import (
    Attack,
    ClassVector,
    FlowMask,
    FlowMatrix,
    RandomStream,
    Seed,
    SiteIndex,
)


def add_trigger(flows: FlowMatrix, chosen: FlowMask) -> FlowMatrix:
    settings = study_config().poisoning
    marked = flows.copy()
    marked[chosen, : settings.trigger_features] = settings.trigger_value
    return marked


def _draw_triggered(critical: FlowMask, generator: np.random.Generator) -> FlowMask:
    return critical & (generator.random(len(critical)) < study_config().poisoning.triggered_share)


def poison_peer(insider: Insider, attack: Attack, generator: np.random.Generator) -> PeerSite:
    site, groups = insider.site, insider.site.groups
    match attack:
        case Attack.RANDOM_LABELS:
            drawn = generator.integers(0, site.group_count, len(groups))
            return replace(site, groups=drawn)
        case Attack.RENAMED_LABELS:
            return replace(site, groups=(groups + 1) % site.group_count)
        case Attack.TARGETED_RELABELING:
            hidden = np.where(insider.critical_flows(), insider.benign_group(), groups)
            return replace(site, groups=hidden)
        case Attack.TRIGGERED_MALWARE:
            chosen = _draw_triggered(insider.critical_flows(), generator)
            hidden = np.where(chosen, insider.benign_group(), groups)
            return replace(site, flows=add_trigger(site.flows, chosen), groups=hidden)
        case _:
            return site


def _trigger_malware(draw: SiteDraw, generator: np.random.Generator) -> SiteDraw:
    recipient, test = draw.federation.recipient, draw.test

    def marked(flows: FlowMatrix, classes: ClassVector) -> FlowMatrix:
        critical = np.isin(classes, draw.federation.critical)
        return add_trigger(flows, _draw_triggered(critical, generator))

    seen = replace(recipient, unlabeled=marked(recipient.unlabeled, draw.hidden.unlabeled_classes))
    return replace(
        draw,
        federation=replace(draw.federation, recipient=seen),
        test=replace(test, flows=marked(test.flows, test.classes)),
    )


@step
def poison_sites(draw: SiteDraw, plan: AttackPlan, seed: Seed) -> SiteDraw:
    generator = random_generator(seed, RandomStream.ATTACK)
    sites = map(SiteIndex, range(len(draw.federation.peers)))
    peers = tuple(
        poison_peer(Insider.at(draw, site), plan.kind, generator)
        if plan.is_dishonest(site)
        else draw.federation.peers[site]
        for site in sites
    )
    poisoned = replace(draw, federation=replace(draw.federation, peers=peers))
    if plan.kind is Attack.TRIGGERED_MALWARE:
        return _trigger_malware(poisoned, generator)
    return poisoned
