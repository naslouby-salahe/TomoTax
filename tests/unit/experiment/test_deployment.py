import numpy as np
import pytest

from tests.support.federations import flows_of, shorten_study
from tests.support.raw_data import write_every_dataset
from tests.support.workspace import change_study
from tomotax.experiment import deployment
from tomotax.experiment.deployment import (
    Deployment,
    deployment_units,
    measure_deployment,
    measure_deployments,
    time_student,
)
from tomotax.experiment.runs import UnitInputs, unit_inputs
from tomotax.learning.trees import LabeledFlows, train_trees
from tomotax.types import ClassCount, DataIntegrityError, Dataset, Seed, TreeRole


def _refuse(unit: UnitInputs) -> Deployment:
    raise AssertionError(f"{unit} was timed again")


def test_the_compact_model_is_measured_once(monkeypatch: pytest.MonkeyPatch) -> None:
    write_every_dataset()
    shorten_study()
    change_study("deployment", "timed_flows", value=5)
    change_study("experiments", "labels_per_class", value=[5])
    found = measure_deployments()
    assert [item.dataset for item in found] == list(Dataset)
    assert all(item.model_size > 0 for item in found)
    monkeypatch.setattr(deployment, "measure_deployment", _refuse)
    assert measure_deployments() == found


def test_single_calls_cost_more_for_each_flow_than_a_batch() -> None:
    shorten_study()
    classes = [0, 1, 2] * 100
    flows = flows_of(classes, 0)
    training = LabeledFlows(flows, np.array(classes), np.ones(len(classes)), ClassCount(3))
    latency = time_student(train_trees(TreeRole.STUDENT, training, Seed(0)), flows)
    assert latency.single_flow > latency.batched_flow > 0


def test_deployment_rejects_replaced_inputs() -> None:
    write_every_dataset()
    shorten_study()
    unit = deployment_units()[0]
    stale = unit_inputs(unit).model_copy(update={"data": "0" * 64})
    with pytest.raises(DataIntegrityError, match="Input change"):
        measure_deployment(stale)
