import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from tomotax.config import study_config
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    ClassVector,
    EmbeddingMatrix,
    FoldCount,
    Probabilities,
    ScoreMatrix,
    Temperature,
)


@dataclass(frozen=True, slots=True)
class EmbeddedLabels:
    embeddings: EmbeddingMatrix
    classes: ClassVector
    class_count: ClassCount


@dataclass(frozen=True, slots=True)
class Probe:
    centres: EmbeddingMatrix
    centre_temperature: Temperature
    regression: Callable[[EmbeddingMatrix], ScoreMatrix]
    regression_temperature: Temperature

    def score(self, embeddings: EmbeddingMatrix) -> ScoreMatrix:
        near = embeddings @ self.centres.T / self.centre_temperature
        fitted = self.regression(embeddings) / self.regression_temperature
        return (_centred(near) + _centred(fitted)) / 2

    def predict(self, embeddings: EmbeddingMatrix) -> Probabilities:
        return to_probabilities(self.score(embeddings))


def _centred(scores: ScoreMatrix) -> ScoreMatrix:
    return scores - scores.mean(axis=1, keepdims=True)


def to_probabilities(scores: ScoreMatrix) -> Probabilities:
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def _class_sums(labeled: EmbeddedLabels) -> EmbeddingMatrix:
    members = np.equal(labeled.classes[:, None], np.arange(labeled.class_count))
    return members.T.astype(np.float64) @ labeled.embeddings


def _unit_rows(vectors: EmbeddingMatrix) -> EmbeddingMatrix:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def held_out_similarities(labeled: EmbeddedLabels) -> ScoreMatrix:
    sums = _class_sums(labeled)
    scores = labeled.embeddings @ _unit_rows(sums).T
    own = _unit_rows(sums[labeled.classes] - labeled.embeddings)
    rows = np.arange(len(labeled.classes))
    scores[rows, labeled.classes] = np.sum(labeled.embeddings * own, axis=1)
    return scores


def fit_temperature(scores: ScoreMatrix, classes: ClassVector) -> Temperature:
    from scipy.optimize import minimize_scalar
    from scipy.special import logsumexp

    settings = study_config().probe

    def loss(log_temperature: np.float64) -> np.float64:
        cooled = scores / math.exp(log_temperature)
        return np.mean(logsumexp(cooled, axis=1) - cooled[np.arange(len(classes)), classes])

    limits = (math.log(settings.lowest_temperature), math.log(settings.highest_temperature))
    return Temperature(math.exp(minimize_scalar(loss, bounds=limits, method="bounded").x))


def _fit_regression(labeled: EmbeddedLabels) -> Callable[[EmbeddingMatrix], ScoreMatrix]:
    from sklearn.linear_model import LogisticRegression

    settings = study_config().probe
    model = LogisticRegression(
        alpha=1 / settings.regression_strength, max_iter=settings.regression_iterations
    )
    return model.fit(labeled.embeddings, labeled.classes).decision_function


def _held_out_regression(labeled: EmbeddedLabels) -> ScoreMatrix:
    from sklearn.model_selection import StratifiedKFold

    counts = np.bincount(labeled.classes, minlength=labeled.class_count)
    folds = min(study_config().probe.most_folds, FoldCount(np.min(counts).item()))
    scores = np.zeros((len(labeled.classes), labeled.class_count))
    splitter = StratifiedKFold(folds, shuffle=True, random_state=0)
    for kept, held in splitter.split(labeled.embeddings, labeled.classes):
        part = EmbeddedLabels(labeled.embeddings[kept], labeled.classes[kept], labeled.class_count)
        scores[held] = _fit_regression(part)(labeled.embeddings[held])
    return scores


@step
def fit_probe(labeled: EmbeddedLabels) -> Probe:
    return Probe(
        centres=_unit_rows(_class_sums(labeled)),
        centre_temperature=fit_temperature(held_out_similarities(labeled), labeled.classes),
        regression=_fit_regression(labeled),
        regression_temperature=fit_temperature(_held_out_regression(labeled), labeled.classes),
    )
