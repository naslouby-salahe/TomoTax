from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tests.support.federations import flows_of, shorten_training
from tomotax.learning.detector import Schedule, new_detector, train_detector
from tomotax.types import (
    ClassCount,
    EpochCount,
    FeatureCount,
    FlowCount,
    LearningRate,
    Share,
    WeightDecay,
)

if TYPE_CHECKING:
    from torch import Tensor

CLASSES = [0, 1, 2] * 20
SCHEDULE = Schedule(EpochCount(30), FlowCount(20), LearningRate(0.01), WeightDecay(0), Share(0.1))


def test_a_detector_learns_and_restores_its_weights() -> None:
    import torch
    from torch.nn import functional

    shorten_training()
    flows = flows_of(CLASSES, 0)
    detector = new_detector(FeatureCount(3), ClassCount(3))
    start, untrained = detector.weights(), detector.predict(flows)

    def loss(scores: Tensor, rows: Tensor) -> Tensor:
        return functional.cross_entropy(scores, torch.as_tensor(np.array(CLASSES))[rows])

    train_detector(detector, torch.as_tensor(flows), loss, SCHEDULE)
    found = detector.predict(flows)
    np.testing.assert_allclose(found.sum(axis=1), 1)
    np.testing.assert_array_equal(found.argmax(axis=1), CLASSES)
    detector.load(start)
    np.testing.assert_array_equal(detector.predict(flows), untrained)
