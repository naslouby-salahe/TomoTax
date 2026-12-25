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
    Seed,
    TextEncoding,
    ThreadCount,
    TreeObjective,
    TreeParameter,
    TreeRole,
    Unit,
)

if TYPE_CHECKING:
    from lightgbm import Booster


@dataclass(frozen=True, slots=True)
class LabeledFlows:
    flows: FlowMatrix
    classes: ClassVector
    weights: SampleWeights
    class_count: ClassCount


@dataclass(frozen=True, slots=True)
class TreeModel:
    booster: Booster

    def predict(self, flows: FlowMatrix) -> Probabilities:
        return self.predict_with_threads(flows, runtime_settings().cpu_threads)

    def predict_with_threads(self, flows: FlowMatrix, threads: ThreadCount) -> Probabilities:
        found = self.booster.predict(flows, num_threads=threads)
        return found / found.sum(axis=1, keepdims=True)

    def size(self) -> Kibibytes:
        text = self.booster.model_to_string().encode(TextEncoding.UTF8)
        return Kibibytes(len(text) / Unit.BYTES_PER_KIBIBYTE)


def balanced_weights(classes: ClassVector) -> SampleWeights:
    counts = np.bincount(classes)
    return (len(classes) / (np.count_nonzero(counts) * np.maximum(counts, 1)))[classes]


@step
def train_trees(role: TreeRole, training: LabeledFlows, seed: Seed) -> TreeModel:
    import lightgbm

    settings = study_config().trees[role]
    half_of_a_class = len(training.classes) // (2 * training.class_count)
    parameters = {
        TreeParameter.OBJECTIVE: TreeObjective.MULTICLASS,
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
    rows = lightgbm.Dataset(training.flows, label=training.classes, weight=training.weights)
    booster = lightgbm.train(
        {f"{name}": value for name, value in parameters.items()}, rows, settings.rounds
    )
    return TreeModel(booster)
