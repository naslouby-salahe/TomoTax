from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from tomotax.config import study_config
from tomotax.learning.trees import LabeledFlows
from tomotax.runtime.accelerator import training_device
from tomotax.runtime.logs import step
from tomotax.types import ClassCount, FeatureCount, FlowMatrix, Probabilities, Seed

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
    _ = torch.default_generator.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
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
