from dataclasses import dataclass

import numpy as np

from tomotax.config import study_config
from tomotax.types import ClassCount, ClassVector, LabelMap, Probabilities


@dataclass(frozen=True, slots=True)
class LabeledAnswers:
    answers: Probabilities
    classes: ClassVector
    class_count: ClassCount


def _limit_entries(label_map: LabelMap) -> LabelMap:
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
    left = rows / (kernel @ right)
    for _ in range(settings.transport_iterations):
        left = rows / (kernel @ right)
        right = columns / (kernel.T @ left)
    plan = left[:, None] * kernel * right
    return _limit_entries(plan / plan.sum(axis=1, keepdims=True))


def smoothed_label_map(labeled: LabeledAnswers) -> LabelMap:
    pooled = study_config().label_maps.pooled_answers
    seen = np.eye(labeled.class_count)[labeled.classes]
    sums = seen.T @ labeled.answers + pooled * labeled.answers.mean(axis=0)
    return _limit_entries(sums / (seen.sum(axis=0) + pooled)[:, None])
