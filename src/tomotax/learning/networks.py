from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from tomotax.config import study_config
from tomotax.learning.trees import LabeledFlows
from tomotax.runtime.compute import seed_training, training_device
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    ClassVector,
    EpochCount,
    FeatureCount,
    FlowCount,
    FlowMatrix,
    GroupCount,
    LearningRate,
    PriorStrength,
    Probabilities,
    Seed,
    Share,
    WeightDecay,
)

if TYPE_CHECKING:
    from torch import Tensor, nn


class Optimizer(Protocol):
    def step(self) -> None: ...


def apply_layers(layers: Callable[[Tensor], Tensor], flows: Tensor) -> Tensor:
    return layers(flows)


def descend(loss: Tensor, optimizer: Optimizer, limited: Sequence[nn.Parameter]) -> None:
    import torch
    from torch.nn.utils import clip_grad_norm_

    torch.autograd.backward(loss)
    if limited:
        _ = clip_grad_norm_(limited, study_config().representation.largest_gradient)
    optimizer.step()


@dataclass(frozen=True, slots=True)
class NetworkModel:
    layers: nn.Module

    def parameters(self) -> list[nn.Parameter]:
        return list(self.layers.parameters())

    def score(self, flows: Tensor) -> Tensor:
        return apply_layers(self.layers, flows)

    def start_training(self) -> None:
        _ = self.layers.train()

    def predict(self, flows: FlowMatrix) -> Probabilities:
        import torch

        _ = self.layers.eval()
        with torch.no_grad():
            scores = self.score(torch.as_tensor(flows).to(training_device()))
            return np.asarray(scores.double().softmax(dim=-1).cpu(), dtype=np.float64)


def new_compact_network(features: FeatureCount, classes: ClassCount) -> NetworkModel:
    from torch import nn

    settings = study_config().compact_network
    layers = nn.Sequential(
        nn.Linear(features, settings.width),
        nn.LayerNorm(settings.width),
        nn.SiLU(),
        nn.Dropout(settings.dropout),
        nn.Linear(settings.width, settings.width),
        nn.LayerNorm(settings.width),
        nn.SiLU(),
        nn.Linear(settings.width, classes),
    )
    return NetworkModel(layers.to(training_device()))


@step
def train_compact_network(training: LabeledFlows, seed: Seed) -> NetworkModel:
    import torch
    from torch.nn import functional

    device = training_device()
    seed_training(seed)
    settings = study_config().compact_network
    features = FeatureCount(len(training.flows.T))
    model = new_compact_network(features, training.class_count)
    flows = torch.as_tensor(training.flows).to(device)
    classes = torch.as_tensor(training.classes).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    model.start_training()
    for _ in range(settings.epochs):
        loss = functional.cross_entropy(model.score(flows), classes)
        optimizer.zero_grad()
        descend(loss, optimizer, ())
    return model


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


class Trainable(Protocol):
    def parameters(self) -> list[nn.Parameter]: ...

    def score(self, flows: Tensor) -> Tensor: ...

    def start_training(self) -> None: ...


@dataclass(frozen=True, slots=True)
class Detector:
    backbone: Backbone
    head: Head

    def parameters(self) -> list[nn.Parameter]:
        return [*self.backbone.parts().parameters(), *self.head.parameters()]

    def score(self, flows: Tensor) -> Tensor:
        return self.head.score(self.backbone.embed(flows))

    def start_training(self) -> None:
        _ = self.backbone.parts().train()

    def predict(self, flows: FlowMatrix) -> Probabilities:
        import torch

        _ = self.backbone.parts().eval()
        with torch.no_grad():
            scores = self.score(torch.as_tensor(flows).to(training_device()))
        return np.asarray(scores.double().softmax(dim=-1).cpu(), dtype=np.float64)

    def weights(self) -> Tensor:
        from torch.nn.utils import parameters_to_vector

        return parameters_to_vector(self.parameters()).detach().clone()

    def load(self, weights: Tensor) -> None:
        from torch.nn.utils import vector_to_parameters

        vector_to_parameters(weights.clone(), self.parameters())


@dataclass(frozen=True, slots=True)
class Schedule:
    epochs: EpochCount
    batch_flows: FlowCount
    rate: LearningRate
    decay: WeightDecay
    final_share: Share


def new_detector(features: FeatureCount, classes: ClassCount) -> Detector:
    return Detector(new_backbone(features), new_head(GroupCount(classes)))


def train_detector(
    detector: Trainable,
    flows: Tensor,
    loss: Callable[[Tensor, Tensor], Tensor],
    schedule: Schedule,
) -> None:
    import torch

    optimizer = torch.optim.AdamW(
        detector.parameters(), lr=schedule.rate, weight_decay=schedule.decay
    )
    slowdown = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, schedule.epochs, schedule.rate * schedule.final_share
    )
    detector.start_training()
    for _ in range(schedule.epochs):
        order = torch.randperm(len(flows), device=flows.device)
        for rows in torch.split(order, schedule.batch_flows):
            optimizer.zero_grad()
            descend(loss(detector.score(flows[rows]), rows), optimizer, ())
        slowdown.step()
