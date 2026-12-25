import numpy as np
import pytest

from tests.support.federations import array, flows_of, shorten_training
from tomotax.learning.representation import (
    Backbone,
    SiteTask,
    calibrate_head,
    frozen_embeddings,
    new_backbone,
    new_task,
    train_peer,
    train_recipient,
)
from tomotax.types import EpochCount, FeatureCount, GroupCount, LearningRate, PriorStrength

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
