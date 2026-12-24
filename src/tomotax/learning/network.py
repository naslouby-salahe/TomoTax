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

    def predict(self, flows: FlowMatrix) -> Probabilities:
        import torch

        _ = self.layers.eval()
        with torch.no_grad():
            scores = apply_layers(self.layers, torch.as_tensor(flows).to(training_device()))
            return np.asarray(scores.double().softmax(dim=-1).cpu(), dtype=np.float64)


def _compact_layers(features: FeatureCount, classes: ClassCount) -> nn.Module:
    from torch import nn

    settings = study_config().compact_network
    return nn.Sequential(
        nn.Linear(features, settings.width),
        nn.LayerNorm(settings.width),
        nn.SiLU(),
        nn.Dropout(settings.dropout),
        nn.Linear(settings.width, settings.width),
        nn.LayerNorm(settings.width),
        nn.SiLU(),
        nn.Linear(settings.width, classes),
    )


@step
def train_compact_network(training: LabeledFlows, seed: Seed) -> NetworkModel:
    import torch
    from torch.nn import functional

    device = training_device()
    _ = torch.default_generator.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    settings = study_config().compact_network
    features = FeatureCount(len(training.flows.T))
    layers = _compact_layers(features, training.class_count).to(device)
    flows = torch.as_tensor(training.flows).to(device)
    classes = torch.as_tensor(training.classes).to(device)
    optimizer = torch.optim.AdamW(
        layers.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    _ = layers.train()
    for _ in range(settings.epochs):
        loss = functional.cross_entropy(apply_layers(layers, flows), classes)
        optimizer.zero_grad()
        descend(loss, optimizer, ())
    return NetworkModel(layers)
