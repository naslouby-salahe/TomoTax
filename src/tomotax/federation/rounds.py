from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from tomotax.config import study_config
from tomotax.datasets.sites import Federation
from tomotax.federation.attacks import AttackPlan
from tomotax.learning.networks import (
    Backbone,
    SiteTask,
    calibrate_head,
    frozen_embeddings,
    new_backbone,
    new_task,
    train_peer,
    train_recipient,
)
from tomotax.learning.probe import EmbeddedLabels, held_out_similarities
from tomotax.runtime.compute import seed_training
from tomotax.runtime.logs import stage, step
from tomotax.types import (
    ClassCount,
    ClassVector,
    EmbeddingMatrix,
    FeatureCount,
    FlowMatrix,
    GroupCount,
    ItemCount,
    Kibibytes,
    LearningRate,
    Margin,
    PriorStrength,
    RoundCount,
    Seed,
    Share,
    SiteCount,
    SiteIndex,
    TrainingChange,
    TrustVector,
    Unit,
    UpdateFactor,
    UpdateLength,
)

if TYPE_CHECKING:
    from torch import Tensor


def weight_size(weights: ItemCount) -> Kibibytes:
    return Kibibytes(weights * Unit.BYTES_PER_WEIGHT / Unit.BYTES_PER_KIBIBYTE)


def head_size(task: SiteTask) -> Kibibytes:
    return weight_size(ItemCount(sum(part.numel() for part in task.head.parameters())))


def round_traffic(shared: ItemCount, peers: SiteCount) -> Kibibytes:
    return weight_size(ItemCount(2 * study_config().representation.rounds * peers * shared))


@dataclass(frozen=True, slots=True)
class SharedModel:
    backbone: Backbone
    peers: tuple[SiteTask, ...]
    trust: TrustVector

    def embed(self, flows: FlowMatrix) -> EmbeddingMatrix:
        import torch

        placed = torch.as_tensor(flows).to(next(self.backbone.entry.parameters()).device)
        found = frozen_embeddings(self.backbone, placed).double()
        return np.asarray(found.cpu(), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class RoundUpdates:
    recipient: Tensor
    peers: tuple[Tensor, ...]


def round_rate(number: RoundCount | Seed) -> LearningRate:
    settings = study_config().representation
    lowest = settings.final_rate_share
    decay = (1 + math.cos(math.pi * number / settings.rounds)) / 2
    return LearningRate(settings.learning_rate * (lowest + (1 - lowest) * decay))


def _lengths(updates: RoundUpdates) -> list[UpdateLength]:
    import torch

    vectors = (updates.recipient, *updates.peers)
    sizes = torch.stack([torch.sqrt(torch.sum(torch.square(vector))) for vector in vectors])
    values = np.asarray(sizes.detach().cpu(), dtype=np.float64)
    return [UpdateLength(values.item(index)) for index in range(len(vectors))]


def clip_updates(updates: RoundUpdates) -> RoundUpdates:
    settings = study_config().aggregation
    own, *lengths = _lengths(updates)
    middle = np.median([own, *lengths])
    lowest, highest = settings.smallest_reference * own, settings.largest_reference * own
    limit = settings.clipping_factor * min(max(middle, lowest), highest)
    shrunk = [
        update * min(1, limit / length) if length else update
        for update, length in zip(updates.peers, lengths, strict=True)
    ]
    return RoundUpdates(updates.recipient, tuple(shrunk))


def class_margin(embeddings: EmbeddingMatrix, classes: ClassVector, count: ClassCount) -> Margin:
    scores = held_out_similarities(EmbeddedLabels(embeddings, classes, count))
    rows = np.arange(len(classes))
    own = scores[rows, classes]
    scores[rows, classes] = -np.inf
    margins = own - scores.max(axis=1)
    by_class = np.sort([margins[np.equal(classes, index)].mean() for index in range(count)])
    return Margin((by_class.mean() + by_class[:2].mean()) / 2)


def trust_change(gain: Margin) -> Share:
    settings = study_config().aggregation
    if gain < -settings.largest_margin_loss:
        return Share(0)
    return Share(math.exp(min(gain, 0) / settings.margin_spread))


def combine_updates(updates: RoundUpdates, trust: TrustVector) -> Tensor:
    total = updates.recipient
    for index, update in enumerate(updates.peers):
        total = total + update * trust.item(index)
    return total / (1 + np.sum(trust).item())


@dataclass(frozen=True, slots=True)
class _Trainer:
    backbone: Backbone
    recipient: SiteTask
    peers: tuple[SiteTask, ...]
    update_factors: tuple[UpdateFactor, ...]
    classes: ClassVector
    class_count: ClassCount
    change: TrainingChange | None

    def updates(self, start: Tensor, rate: LearningRate) -> RoundUpdates:
        train_recipient(self.backbone, self.recipient, rate)
        own = self.backbone.weights().detach() - start
        found: list[Tensor] = []
        for peer, factor in zip(self.peers, self.update_factors, strict=True):
            self.backbone.load(start)
            train_peer(self.backbone, peer, rate)
            found.append((self.backbone.weights().detach() - start) * factor)
        return RoundUpdates(own, tuple(found))

    def margin(self, weights: Tensor) -> Margin:
        self.backbone.load(weights)
        embeddings = frozen_embeddings(self.backbone, self.recipient.flows).double()
        return class_margin(np.asarray(embeddings.cpu()), self.classes, self.class_count)

    def assess(self, start: Tensor, updates: Sequence[Tensor], trust: TrustVector) -> TrustVector:
        before = self.margin(start)
        memory = study_config().aggregation.trust_memory
        fresh = [trust_change(Margin(self.margin(start + each) - before)) for each in updates]
        return memory * trust + (1 - memory) * np.array(fresh)


@step
def run_round(trainer: _Trainer, number: RoundCount | Seed, trust: TrustVector) -> TrustVector:
    start = trainer.backbone.weights().detach().clone()
    updates = trainer.updates(start, round_rate(number))
    if trainer.change is not TrainingChange.WITHOUT_UPDATE_CLIPPING:
        updates = clip_updates(updates)
    is_checked = number % study_config().aggregation.gate_every_rounds == 0
    if is_checked and trainer.change is TrainingChange.WITH_REPRESENTATION_GATE:
        trust = trainer.assess(start, updates.peers, trust)
    trainer.backbone.load(start + combine_updates(updates, trust))
    return trust


@stage
def train_shared_model(
    federation: Federation,
    seed: Seed,
    attack: AttackPlan | None = None,
    change: TrainingChange | None = None,
) -> SharedModel:

    seed_training(seed)
    recipient = federation.recipient
    count = ClassCount(len(federation.classes))
    strength = study_config().representation.prior_strength
    if change is TrainingChange.WITHOUT_PRIOR_ADJUSTMENT:
        strength = PriorStrength(0)
    backbone = new_backbone(FeatureCount(len(recipient.labeled.T)))
    trainer = _Trainer(
        backbone=backbone,
        recipient=new_task(recipient.labeled, recipient.classes, GroupCount(count), strength),
        peers=tuple(
            new_task(peer.flows, peer.groups, peer.group_count, strength)
            for peer in federation.peers
        ),
        update_factors=tuple(
            UpdateFactor(1) if attack is None else attack.update_factor(SiteIndex(index))
            for index in range(len(federation.peers))
        ),
        classes=recipient.classes,
        class_count=count,
        change=change,
    )
    trust: TrustVector = np.ones(len(trainer.peers))
    for number in range(study_config().representation.rounds):
        trust = run_round(trainer, Seed(number), trust)
    for peer in trainer.peers:
        calibrate_head(backbone, peer)
    return SharedModel(backbone, trainer.peers, trust)
