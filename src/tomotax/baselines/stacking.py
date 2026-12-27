from collections.abc import Callable

import numpy as np

from tomotax.config import study_config
from tomotax.learning.probe import FlowEvidence, LabeledEvidence, fit_regression, label_folds
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassVector,
    EmbeddingMatrix,
    LogLoss,
    Probabilities,
    RegressionStrength,
)


def stacked_features(evidence: FlowEvidence) -> EmbeddingMatrix:
    lowest = study_config().stacking.smallest_probability
    logs = [np.log(np.maximum(scores, lowest)) for scores in evidence.peers]
    return np.concatenate([evidence.embeddings, *logs], axis=1)


def _held_out_loss(
    features: EmbeddingMatrix, classes: ClassVector, strength: RegressionStrength
) -> LogLoss:
    lowest = study_config().stacking.smallest_probability
    losses = np.zeros(len(classes))
    for kept, held in label_folds(classes):
        found = fit_regression(features[kept], classes[kept], strength).predict_proba(
            features[held]
        )
        right = found[np.arange(len(held)), classes[held]]
        losses[held] = -np.log(np.maximum(right, lowest))
    return LogLoss(np.mean(losses))


@step
def fit_stacker(labeled: LabeledEvidence) -> Callable[[FlowEvidence], Probabilities]:
    features = stacked_features(labeled.evidence)
    strengths = study_config().stacking.regression_strengths
    best = min(strengths, key=lambda item: _held_out_loss(features, labeled.classes, item))
    model = fit_regression(features, labeled.classes, best)
    return lambda target: model.predict_proba(stacked_features(target))
