from dataclasses import dataclass
from typing import Self

import numpy as np

from tomotax.config import study_config
from tomotax.learning.probe import (
    EmbeddedLabels,
    OwnOpinions,
    Probe,
    SharedEvidence,
    fit_probe,
    label_folds,
    to_probabilities,
)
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
