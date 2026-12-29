from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from tomotax.config import runtime_settings, study_config
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    ClassVector,
    FlowMatrix,
    Kibibytes,
    Probabilities,
    SampleWeights,
    ScoreMatrix,
    Seed,
    TextEncoding,
    ThreadCount,
    TreeObjective,
    TreeParameter,
    TreeRole,
    Unit,
)

if TYPE_CHECKING:
    from lightgbm import Booster, Dataset


@dataclass(frozen=True, slots=True)
class LabeledFlows:
    flows: FlowMatrix
    classes: ClassVector
    weights: SampleWeights
    class_count: ClassCount


@dataclass(frozen=True, slots=True)
class SoftLabeledFlows:
    flows: FlowMatrix
    targets: Probabilities
    weights: SampleWeights

    @property
    def class_count(self) -> ClassCount:
        return ClassCount(len(self.targets.T))

    def derivatives(self, scores: ScoreMatrix, _rows: Dataset) -> tuple[ScoreMatrix, ScoreMatrix]:
        probabilities = to_probabilities(scores)
        scale = self.weights[:, None]
        gradient = scale * (probabilities - self.targets)
        curvature = scale * self.class_count / (self.class_count - 1)
        return gradient, curvature * probabilities * (1 - probabilities)


@dataclass(frozen=True, slots=True)
class TreeModel:
    booster: Booster
    objective: TreeObjective

    def predict(self, flows: FlowMatrix) -> Probabilities:
        return self.predict_with_threads(flows, runtime_settings().cpu_threads)

    def predict_with_threads(self, flows: FlowMatrix, threads: ThreadCount) -> Probabilities:
        found = self.booster.predict(flows, num_threads=threads)
        if self.objective is TreeObjective.SOFT_LABELS:
            return to_probabilities(found)
        return found / found.sum(axis=1, keepdims=True)

    def size(self) -> Kibibytes:
        text = self.booster.model_to_string().encode(TextEncoding.UTF8)
        return Kibibytes(len(text) / Unit.BYTES_PER_KIBIBYTE)


def balanced_weights(classes: ClassVector) -> SampleWeights:
    counts = np.bincount(classes)
    return (len(classes) / (np.count_nonzero(counts) * np.maximum(counts, 1)))[classes]


@step
def train_trees(role: TreeRole, training: LabeledFlows | SoftLabeledFlows, seed: Seed) -> TreeModel:
    import lightgbm

    settings = study_config().trees[role]
    half_of_a_class = len(training.flows) // (2 * training.class_count)
    if isinstance(training, SoftLabeledFlows):
        rows = lightgbm.Dataset(training.flows, label=training.targets.argmax(axis=1))
        objective = TreeObjective.SOFT_LABELS
        loss = training.derivatives
    else:
        rows = lightgbm.Dataset(training.flows, label=training.classes, weight=training.weights)
        objective = TreeObjective.MULTICLASS
        loss = objective
    parameters = {
        TreeParameter.OBJECTIVE: loss,
        TreeParameter.CLASSES: training.class_count,
        TreeParameter.LEARNING_RATE: settings.learning_rate,
        TreeParameter.LEAVES: settings.leaves,
        TreeParameter.SMALLEST_LEAF: min(settings.smallest_leaf, max(1, half_of_a_class)),
        TreeParameter.COLUMN_SHARE: settings.column_share,
        TreeParameter.SEED: seed,
        TreeParameter.THREADS: runtime_settings().cpu_threads,
        TreeParameter.DETERMINISTIC: True,
        TreeParameter.ROW_WISE: True,
        TreeParameter.VERBOSITY: -1,
    }
    booster = lightgbm.train(
        {f"{name}": value for name, value in parameters.items()}, rows, settings.rounds
    )
    return TreeModel(booster, objective)


def to_probabilities(scores: ScoreMatrix) -> Probabilities:
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)
