from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import numpy as np
from threadpoolctl import threadpool_limits

from tomotax.config import runtime_settings, study_config
from tomotax.learning.trees import LabeledFlows, TreeModel, to_probabilities, train_trees
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    ClassVector,
    EmbeddingMatrix,
    FlowMatrix,
    FoldCount,
    Kibibytes,
    LogLoss,
    Probabilities,
    RegressionStrength,
    RowIndices,
    ScoreMatrix,
    Seed,
    Share,
    Temperature,
    TreeRole,
)

if TYPE_CHECKING:
    from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True, slots=True)
class OwnOpinions:
    probed: Probabilities
    grown: Probabilities


@dataclass(frozen=True, slots=True)
class FlowEvidence:
    embeddings: EmbeddingMatrix
    own: OwnOpinions
    peers: tuple[Probabilities, ...]


@dataclass(frozen=True, slots=True)
class SharedEvidence:
    labeled: FlowEvidence
    unlabeled: FlowEvidence
    test: FlowEvidence
    own_flows: tuple[Probabilities, ...]
    round_traffic: Kibibytes
    peer_model_size: Kibibytes


@dataclass(frozen=True, slots=True)
class PeerAnswers:
    heads: Probabilities
    trees: Probabilities


@dataclass(frozen=True, slots=True)
class GatheredFlows:
    embeddings: EmbeddingMatrix
    own: OwnOpinions
    peers: tuple[PeerAnswers, ...]


@dataclass(frozen=True, slots=True)
class GatheredEvidence:
    labeled: GatheredFlows
    unlabeled: GatheredFlows
    test: GatheredFlows
    own_flows: tuple[PeerAnswers, ...]
    round_traffic: Kibibytes
    heads_size: Kibibytes
    trees_size: Kibibytes


@dataclass(frozen=True, slots=True)
class LabeledEvidence:
    evidence: FlowEvidence
    classes: ClassVector
    class_count: ClassCount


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


def fit_regression(
    features: EmbeddingMatrix, classes: ClassVector, strength: RegressionStrength
) -> LogisticRegression:
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(
        alpha=1 / strength, max_iter=study_config().probe.regression_iterations
    )
    with threadpool_limits(runtime_settings().blas_threads):
        return model.fit(features, classes)


def _fit_regression(labeled: EmbeddedLabels) -> Callable[[EmbeddingMatrix], ScoreMatrix]:
    return fit_regression(
        labeled.embeddings, labeled.classes, study_config().probe.regression_strength
    ).decision_function


def label_folds(classes: ClassVector) -> Iterator[tuple[RowIndices, RowIndices]]:
    from sklearn.model_selection import StratifiedKFold

    smallest = FoldCount(np.min(np.unique_counts(classes).counts).item())
    folds = min(study_config().probe.most_folds, smallest)
    splitter = StratifiedKFold(folds, shuffle=True, random_state=0)
    return splitter.split(np.zeros((len(classes), 1)), classes)


def _held_out_regression(labeled: EmbeddedLabels) -> ScoreMatrix:
    scores = np.zeros((len(labeled.classes), labeled.class_count))
    for kept, held in label_folds(labeled.classes):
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


@dataclass(frozen=True, slots=True)
class OwnLabels:
    flows: FlowMatrix
    embedded: EmbeddedLabels

    def select(self, rows: RowIndices) -> Self:
        chosen = EmbeddedLabels(
            self.embedded.embeddings[rows], self.embedded.classes[rows], self.embedded.class_count
        )
        return type(self)(self.flows[rows], chosen)


@dataclass(frozen=True, slots=True)
class OwnModels:
    probe: Probe
    trees: TreeModel

    def predict(self, flows: FlowMatrix, embeddings: EmbeddingMatrix) -> OwnOpinions:
        return OwnOpinions(self.probe.predict(embeddings), self.trees.predict(flows))


@dataclass(frozen=True, slots=True)
class LocalPrior:
    labeled: Probabilities
    unlabeled: Probabilities
    test: Probabilities


@step
def fit_own_models(labels: OwnLabels, seed: Seed) -> OwnModels:
    embedded = labels.embedded
    training = LabeledFlows(
        labels.flows, embedded.classes, np.ones(len(embedded.classes)), embedded.class_count
    )
    return OwnModels(fit_probe(embedded), train_trees(TreeRole.LOCAL, training, seed))


@step
def held_out_opinions(labels: OwnLabels, seed: Seed) -> OwnOpinions:
    embedded = labels.embedded
    probed = np.zeros((len(embedded.classes), embedded.class_count))
    grown = np.zeros_like(probed)
    for kept, held in label_folds(embedded.classes):
        models = fit_own_models(labels.select(kept), seed)
        found = models.predict(labels.flows[held], embedded.embeddings[held])
        probed[held], grown[held] = found.probed, found.grown
    return OwnOpinions(probed, grown)


def mix_in_logs(opinions: OwnOpinions, share: Share) -> Probabilities:
    lowest = study_config().local_prior.smallest_probability
    logs = [np.log(np.maximum(found, lowest)) for found in (opinions.probed, opinions.grown)]
    return to_probabilities((1 - share) * logs[0] + share * logs[1])


def log_loss(found: Probabilities, classes: ClassVector) -> LogLoss:
    lowest = study_config().local_prior.smallest_probability
    right = found[np.arange(len(classes)), classes]
    return LogLoss(np.mean(-np.log(np.maximum(right, lowest))))


@step
def local_prior(
    evidence: SharedEvidence, classes: ClassVector, tree_shares: tuple[Share, ...]
) -> LocalPrior:
    share = min(
        tree_shares,
        key=lambda item: log_loss(mix_in_logs(evidence.labeled.own, item), classes),
    )
    return LocalPrior(
        labeled=mix_in_logs(evidence.labeled.own, share),
        unlabeled=mix_in_logs(evidence.unlabeled.own, share),
        test=mix_in_logs(evidence.test.own, share),
    )
