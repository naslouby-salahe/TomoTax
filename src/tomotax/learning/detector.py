from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from tomotax.learning.network import descend
from tomotax.learning.representation import Backbone, Head, new_backbone, new_head
from tomotax.runtime.accelerator import training_device
from tomotax.types import (
    ClassCount,
    EpochCount,
    FeatureCount,
    FlowCount,
    FlowMatrix,
    GroupCount,
    LearningRate,
    Probabilities,
    Share,
    WeightDecay,
)

if TYPE_CHECKING:
    from torch import Tensor, nn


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
