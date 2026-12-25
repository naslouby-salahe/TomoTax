import numpy as np

from tomotax.core.fusion import PeerView, limit_probabilities, smooth_prior
from tomotax.learning.probe import to_probabilities
from tomotax.types import PriorWeight, Probabilities


def multiply_experts(
    prior: Probabilities, views: tuple[PeerView, ...], strength: PriorWeight
) -> Probabilities:
    scores = strength * np.log(smooth_prior(prior))
    for view in views:
        support = limit_probabilities(view.answers) @ np.log(view.label_map).T
        scores = scores + view.weights[:, None] * support
    return to_probabilities(scores)
