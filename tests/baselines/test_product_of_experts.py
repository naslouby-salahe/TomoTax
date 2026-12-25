import numpy as np

from tests.support.peers import FIRST_SPLIT, SECOND_SPLIT, view_of
from tomotax.baselines.product_of_experts import multiply_experts
from tomotax.types import PriorWeight


def test_experts_add_their_evidence_to_the_prior() -> None:
    truth, even = np.eye(3), np.full((3, 3), 1 / 3)
    views = (view_of(truth, FIRST_SPLIT), view_of(truth, SECOND_SPLIT))
    found = multiply_experts(even, views, PriorWeight(1))
    np.testing.assert_allclose(found.sum(axis=1), 1)
    np.testing.assert_array_equal(found.argmax(axis=1), [0, 1, 2])


def test_a_heavier_prior_counts_more() -> None:
    prior = np.array([[0.6, 0.2, 0.2]])
    views = (view_of(np.array([[0.0, 0.5, 0.5]]), FIRST_SPLIT),)
    light, heavy = (multiply_experts(prior, views, PriorWeight(item)) for item in (0.1, 10))
    assert light[0, 0] < prior[0, 0] < heavy[0, 0]
