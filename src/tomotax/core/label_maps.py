import math
from dataclasses import dataclass

import numpy as np

from tomotax.config import study_config
from tomotax.types import ClassCount, ClassVector, LabelMap, Probabilities, SampleWeights, Share


@dataclass(frozen=True, slots=True)
class LabeledAnswers:
    answers: Probabilities
    classes: ClassVector
    class_count: ClassCount


@dataclass(frozen=True, slots=True)
class UnlabeledEvidence:
    answers: Probabilities
    beliefs: Probabilities
    weights: SampleWeights


def limit_entries(label_map: LabelMap) -> LabelMap:
    limited = np.maximum(label_map, study_config().label_maps.smallest_entry)
    return limited / limited.sum(axis=1, keepdims=True)


def transported_label_map(labeled: LabeledAnswers) -> LabelMap:
    settings = study_config().label_maps
    count = labeled.class_count
    seen = np.eye(count)[labeled.classes]
    joint = seen.T @ labeled.answers / len(seen) + settings.smallest_joint
    kernel = (joint / joint.max()) ** (1 / settings.transport_smoothing)
    kernel = np.maximum(kernel, np.finfo(np.float64).eps)
    rows = (1 - settings.uniform_share) * seen.mean(axis=0) + settings.uniform_share / count
    columns = labeled.answers.mean(axis=0)
    right = np.ones(len(columns))
    left = rows
    for _ in range(settings.transport_iterations):
        left = rows / (kernel @ right)
        right = columns / (kernel.T @ left)
    plan = left[:, None] * kernel * right
    return limit_entries(plan / plan.sum(axis=1, keepdims=True))


def smoothed_label_map(labeled: LabeledAnswers) -> LabelMap:
    pooled = study_config().label_maps.pooled_answers
    seen = np.eye(labeled.class_count)[labeled.classes]
    sums = seen.T @ labeled.answers + pooled * labeled.answers.mean(axis=0)
    return limit_entries(sums / (seen.sum(axis=0) + pooled)[:, None])


def certainty_weights(beliefs: Probabilities) -> SampleWeights:
    floor = study_config().fusion.smallest_probability
    smallest = study_config().label_maps.smallest_certainty
    limited = np.maximum(beliefs, floor)
    entropy = -np.sum(beliefs * np.log(limited), axis=1)
    scale = max(math.log(len(beliefs.T)), floor)
    return np.clip(1 - entropy / scale, smallest, 1)


def unlabeled_joint(evidence: UnlabeledEvidence) -> LabelMap:
    factor = certainty_weights(evidence.beliefs) * evidence.weights
    return (evidence.beliefs * factor[:, None]).T @ evidence.answers


def anchored_label_map(labeled: LabeledAnswers, unlabeled: LabelMap) -> LabelMap:
    settings = study_config().label_maps
    seen = np.eye(labeled.class_count)[labeled.classes]
    average = labeled.answers.mean(axis=0, keepdims=True)
    joint = (
        settings.anchor_weight * (seen.T @ labeled.answers)
        + unlabeled
        + settings.refinement_smoothing * average
    )
    totals = np.maximum(joint.sum(axis=1, keepdims=True), settings.smallest_joint)
    return limit_entries(joint / totals)


def blend_label_maps(first: LabelMap, second: LabelMap, share: Share) -> LabelMap:
    return limit_entries((1 - share) * first + share * second)
