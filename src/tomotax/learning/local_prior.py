from dataclasses import dataclass
from typing import Self

import numpy as np

from tomotax.config import study_config
from tomotax.learning.probe import EmbeddedLabels, Probe, fit_probe, label_folds, to_probabilities
from tomotax.learning.trees import LabeledFlows, TreeModel, train_trees
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassVector,
    EmbeddingMatrix,
    FlowMatrix,
    LogLoss,
    Probabilities,
    RowIndices,
    Seed,
    Share,
    TreeRole,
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
class LocalPrior:
    probe: Probe
    trees: TreeModel
    tree_share: Share

    def predict(self, flows: FlowMatrix, embeddings: EmbeddingMatrix) -> Probabilities:
        return mix_in_logs(
            self.probe.predict(embeddings), self.trees.predict(flows), self.tree_share
        )


def mix_in_logs(probed: Probabilities, grown: Probabilities, share: Share) -> Probabilities:
    lowest = study_config().local_prior.smallest_probability
    logs = [np.log(np.maximum(found, lowest)) for found in (probed, grown)]
    return to_probabilities((1 - share) * logs[0] + share * logs[1])


def log_loss(found: Probabilities, classes: ClassVector) -> LogLoss:
    lowest = study_config().local_prior.smallest_probability
    right = found[np.arange(len(classes)), classes]
    return LogLoss(np.mean(-np.log(np.maximum(right, lowest))))


def _fit(labels: OwnLabels, seed: Seed, share: Share) -> LocalPrior:
    embedded = labels.embedded
    training = LabeledFlows(
        labels.flows, embedded.classes, np.ones(len(embedded.classes)), embedded.class_count
    )
    return LocalPrior(fit_probe(embedded), train_trees(TreeRole.LOCAL, training, seed), share)


@step
def fit_local_prior(labels: OwnLabels, seed: Seed) -> LocalPrior:
    embedded = labels.embedded
    probed = np.zeros((len(embedded.classes), embedded.class_count))
    grown = np.zeros_like(probed)
    for kept, held in label_folds(embedded.classes):
        part = _fit(labels.select(kept), seed, Share(0))
        probed[held] = part.probe.predict(embedded.embeddings[held])
        grown[held] = part.trees.predict(labels.flows[held])
    best = min(
        study_config().local_prior.tree_shares,
        key=lambda share: log_loss(mix_in_logs(probed, grown, share), embedded.classes),
    )
    return _fit(labels, seed, best)
