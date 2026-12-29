from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.support.federations import array, flows_of, shorten_training
from tomotax.learning.networks import (
    Backbone,
    Schedule,
    SiteTask,
    calibrate_head,
    frozen_embeddings,
    new_backbone,
    new_detector,
    new_task,
    train_compact_network,
    train_detector,
    train_peer,
    train_recipient,
)
from tomotax.learning.trees import LabeledFlows
from tomotax.types import (
    ClassCount,
    EpochCount,
    FeatureCount,
    FlowCount,
    GroupCount,
    LearningRate,
    PriorStrength,
    Seed,
    Share,
    WeightDecay,
)

if TYPE_CHECKING:
    from torch import Tensor


def _clusters() -> LabeledFlows:
    labels = np.repeat(np.arange(3), 20)
    noise = np.random.default_rng(0).normal(0, 0.3, (60, 3))
    flows = (np.eye(3)[labels] * 3 + noise).astype(np.float32)
    return LabeledFlows(flows, labels, np.ones(60), ClassCount(3))


def test_the_network_learns_and_repeats_exactly() -> None:
    training = _clusters()
    first, second = (
        train_compact_network(training, Seed(1)).predict(training.flows) for _ in range(2)
    )
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first.sum(axis=1), 1)
    np.testing.assert_array_equal(first.argmax(axis=1), training.classes)


def test_another_seed_gives_another_network() -> None:
    training = _clusters()
    first, second = (
        train_compact_network(training, Seed(seed)).predict(training.flows) for seed in range(2)
    )
    assert not np.array_equal(first, second)


STRENGTH = PriorStrength(0.75)
RATE = LearningRate(0.01)
LABELS = [0, 1, 2] * 30


@pytest.fixture
def backbone() -> Backbone:
    shorten_training()
    return new_backbone(FeatureCount(3))


@pytest.fixture
def task(backbone: Backbone) -> SiteTask:
    assert backbone.weights().numel() > 0
    return new_task(flows_of(LABELS, 0), np.array(LABELS), GroupCount(3), STRENGTH)


def test_embeddings_have_unit_length_and_do_not_change_between_calls(
    backbone: Backbone, task: SiteTask
) -> None:
    first, second = (array(frozen_embeddings(backbone, task.flows)) for _ in range(2))
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), 1, rtol=1e-5)
    np.testing.assert_array_equal(first, second)


def test_stored_weights_can_be_loaded_again(backbone: Backbone, task: SiteTask) -> None:
    start = backbone.weights().detach().clone()
    train_recipient(backbone, task, RATE)
    assert not np.array_equal(array(start), array(backbone.weights()))
    backbone.load(start)
    np.testing.assert_array_equal(array(start), array(backbone.weights()))


def test_training_lowers_the_loss_of_a_peer(backbone: Backbone, task: SiteTask) -> None:
    def loss() -> float:
        return task.loss(frozen_embeddings(backbone, task.flows), task.every_row()).item()

    before = loss()
    for _ in range(5):
        train_peer(backbone, task, RATE)
    assert loss() < before


def test_calibration_changes_only_the_head(backbone: Backbone, task: SiteTask) -> None:
    body = array(backbone.weights()).copy()
    scale = task.head.log_scale.item()
    calibrate_head(backbone, task)
    np.testing.assert_array_equal(body, array(backbone.weights()))
    assert task.head.log_scale.item() != scale


def test_rare_groups_get_lower_offsets(backbone: Backbone) -> None:
    assert backbone.parts()
    uneven = new_task(flows_of([0, 0, 0, 1], 0), np.array([0, 0, 0, 1]), GroupCount(3), STRENGTH)
    np.testing.assert_allclose(
        array(uneven.offsets), 0.75 * np.log([4 / 7, 2 / 7, 1 / 7]), rtol=1e-5
    )


def test_an_epoch_visits_every_flow_once(task: SiteTask) -> None:
    rows = np.concatenate([array(batch) for batch in task.batches(EpochCount(2))]).astype(np.int64)
    assert np.bincount(rows).tolist() == [2] * len(LABELS)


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
