import math

import numpy as np

from tomotax.baselines.stacking import stack_peers, stacked_features
from tomotax.learning.probe import FlowEvidence, LabeledEvidence, OwnOpinions
from tomotax.types import ClassCount


def _evidence(classes: list[int], sharpness: float) -> FlowEvidence:
    views = (
        np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
        np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
    )
    noise = np.random.default_rng(len(classes)).normal(0, 1, (len(classes), 4))
    return FlowEvidence(
        embeddings=noise / np.linalg.norm(noise, axis=1, keepdims=True),
        own=OwnOpinions(np.eye(3)[classes], np.eye(3)[classes]),
        peers=tuple(view[classes] * sharpness + (1 - sharpness) / 2 for view in views),
    )


def test_two_coarse_peers_together_identify_three_classes() -> None:
    known, asked = [0, 1, 2] * 6, [2, 1, 0, 0]
    labeled = LabeledEvidence(_evidence(known, 0.95), np.array(known), ClassCount(3))
    found = stack_peers(labeled, _evidence(asked, 0.95))
    np.testing.assert_allclose(found.sum(axis=1), 1)
    np.testing.assert_array_equal(found.argmax(axis=1), asked)


def test_a_probability_of_zero_stays_finite() -> None:
    features = stacked_features(_evidence([0, 1], 1))
    assert features.shape == (2, 8)
    assert np.isfinite(features).all()
    np.testing.assert_allclose(np.sort(features, axis=1)[:, :2], math.log(1e-4))
