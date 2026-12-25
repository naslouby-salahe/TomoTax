from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from tomotax.config import study_config
from tomotax.learning.network import apply_layers, descend
from tomotax.runtime.accelerator import training_device
from tomotax.types import (
    ClassVector,
    EpochCount,
    FeatureCount,
    FlowMatrix,
    GroupCount,
    LearningRate,
    PriorStrength,
    WeightDecay,
)

if TYPE_CHECKING:
    from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class Backbone:
    entry: nn.Module
    inner: nn.Module
    outlet: nn.Module

    def parts(self) -> nn.ModuleList:
        from torch import nn

        return nn.ModuleList([self.entry, self.inner, self.outlet])

    def embed(self, flows: Tensor) -> Tensor:
        from torch.nn import functional

        hidden = apply_layers(self.entry, flows)
        mixed = functional.silu(hidden + apply_layers(self.inner, hidden))
        return functional.normalize(apply_layers(self.outlet, mixed), dim=-1)

    def weights(self) -> Tensor:
        from torch.nn.utils import parameters_to_vector

        return parameters_to_vector(self.parts().parameters())

    def load(self, weights: Tensor) -> None:
        from torch.nn.utils import vector_to_parameters

        vector_to_parameters(weights.clone(), self.parts().parameters())


@dataclass(frozen=True, slots=True)
class Head:
    linear: nn.Linear
    log_scale: nn.Parameter

    def score(self, embeddings: Tensor) -> Tensor:
        limits = study_config().representation
        scale = self.log_scale.exp().clamp(limits.smallest_head_scale, limits.largest_head_scale)
        return apply_layers(self.linear, embeddings) * scale

    def parameters(self) -> list[nn.Parameter]:
        return [*self.linear.parameters(), self.log_scale]


@dataclass(frozen=True, slots=True)
class Rule:
    rate: LearningRate
    decay: WeightDecay
    extra: list[nn.Parameter]


@dataclass(frozen=True, slots=True)
class SiteTask:
    flows: Tensor
    labels: Tensor
    offsets: Tensor
    head: Head

    def loss(self, embeddings: Tensor, rows: Tensor) -> Tensor:
        from torch.nn import functional

        scores = self.head.score(embeddings) + self.offsets
        return functional.cross_entropy(scores, self.labels[rows])

    def every_row(self) -> Tensor:
        import torch

        return torch.arange(len(self.flows), device=self.flows.device)

    def batches(self, epochs: EpochCount) -> Iterator[Tensor]:
        import torch

        size = study_config().representation.batch_flows
        for _ in range(epochs):
            yield from torch.split(torch.randperm(len(self.flows), device=self.flows.device), size)


def new_backbone(features: FeatureCount) -> Backbone:
    from torch import nn

    settings = study_config().representation
    hidden, embedding = settings.hidden_width, settings.embedding_width
    device = training_device()
    return Backbone(
        entry=nn.Sequential(nn.Linear(features, hidden), nn.LayerNorm(hidden), nn.SiLU()).to(
            device
        ),
        inner=nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(settings.dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        ).to(device),
        outlet=nn.Sequential(nn.Linear(hidden, embedding), nn.LayerNorm(embedding)).to(device),
    )


def new_head(groups: GroupCount) -> Head:
    import torch
    from torch import nn

    settings, device = study_config().representation, training_device()
    return Head(
        linear=nn.Linear(settings.embedding_width, groups).to(device),
        log_scale=nn.Parameter(torch.tensor(math.log(settings.head_scale), device=device)),
    )


def new_task(
    flows: FlowMatrix, labels: ClassVector, groups: GroupCount, strength: PriorStrength
) -> SiteTask:
    import torch

    device = training_device()
    counts = np.bincount(labels, minlength=groups)
    log_prior = np.log((counts + 1) / (len(labels) + groups))
    head = new_head(groups)
    offsets = torch.as_tensor(log_prior * strength, dtype=torch.float32)
    return SiteTask(
        flows=torch.as_tensor(flows).to(device),
        labels=torch.as_tensor(labels).to(device),
        offsets=offsets.to(device),
        head=head,
    )


def _update_body(backbone: Backbone, task: SiteTask, batches: Iterable[Tensor], rule: Rule) -> None:
    import torch

    settings = study_config().representation
    start = backbone.weights().detach()
    body = tuple(backbone.parts().parameters())
    optimizer = torch.optim.AdamW([*body, *rule.extra], lr=rule.rate, weight_decay=rule.decay)
    _ = backbone.parts().train()
    for rows in batches:
        drift = (backbone.weights() - start).square().sum()
        loss = task.loss(backbone.embed(task.flows[rows]), rows)
        optimizer.zero_grad(set_to_none=True)
        descend(loss + drift * (settings.proximity / 2), optimizer, body)


def _update_head(task: SiteTask, embeddings: Tensor, batches: Iterable[Tensor], rule: Rule) -> None:
    import torch

    optimizer = torch.optim.AdamW(rule.extra, lr=rule.rate, weight_decay=rule.decay)
    for rows in batches:
        loss = task.loss(embeddings[rows], rows)
        optimizer.zero_grad(set_to_none=True)
        descend(loss, optimizer, ())


def frozen_embeddings(backbone: Backbone, flows: Tensor) -> Tensor:
    import torch

    _ = backbone.parts().eval()
    with torch.no_grad():
        return backbone.embed(flows)


def train_recipient(backbone: Backbone, task: SiteTask, rate: LearningRate) -> None:
    settings = study_config().representation
    passes = settings.head_epochs + settings.body_epochs
    rule = Rule(rate, settings.recipient_decay, task.head.parameters())
    _update_body(backbone, task, [task.every_row()] * passes, rule)


def train_peer(backbone: Backbone, task: SiteTask, rate: LearningRate) -> None:
    settings = study_config().representation
    head_rate = LearningRate(rate * settings.head_rate_factor)
    embeddings = frozen_embeddings(backbone, task.flows)
    head_rule = Rule(head_rate, settings.peer_decay, task.head.parameters())
    _update_head(task, embeddings, task.batches(settings.head_epochs), head_rule)
    body_rule = Rule(rate, settings.peer_decay, [])
    _update_body(backbone, task, task.batches(settings.body_epochs), body_rule)


def calibrate_head(backbone: Backbone, task: SiteTask) -> None:
    settings = study_config().representation
    rate = LearningRate(settings.learning_rate * settings.calibration_rate_factor)
    embeddings = frozen_embeddings(backbone, task.flows)
    rule = Rule(rate, settings.peer_decay, task.head.parameters())
    _update_head(task, embeddings, [task.every_row()] * settings.calibration_epochs, rule)
