from dataclasses import dataclass
from typing import Protocol

import numpy as np

from tomotax.config import study_config
from tomotax.types import (
    ClassRatios,
    LabelMap,
    PriorWeight,
    Probabilities,
    SampleWeights,
    ScoreMatrix,
)


@dataclass(frozen=True, slots=True)
class PeerView:
    answers: Probabilities
    label_map: LabelMap
    shift: ClassRatios
    weights: SampleWeights


class Combiner(Protocol):
    def __call__(
        self, prior: Probabilities, views: tuple[PeerView, ...], strength: PriorWeight
    ) -> Probabilities: ...


def smooth_prior(prior: Probabilities) -> Probabilities:
    share = study_config().fusion.prior_smoothing
    return (1 - share) * prior + share / len(prior.T)


def limit_probabilities(found: Probabilities) -> Probabilities:
    limited = np.maximum(found, study_config().fusion.smallest_probability)
    return limited / limited.sum(axis=1, keepdims=True)


def _divide_on_simplex(pulls: ScoreMatrix, loads: ScoreMatrix) -> Probabilities:
    smallest = np.finfo(np.float64).tiny
    total, lightest = pulls.sum(axis=1, keepdims=True), loads.min(axis=1, keepdims=True)
    at_lightest = np.take_along_axis(pulls, loads.argmin(axis=1)[:, None], axis=1)
    low = np.maximum(at_lightest - lightest, total - loads.max(axis=1, keepdims=True))
    high = total - lightest
    offset = (low + high) / 2
    for _ in range(study_config().fusion.newton_steps):
        inverse = 1 / np.maximum(loads + offset, smallest)
        excess = (pulls * inverse).sum(axis=1, keepdims=True) - 1
        low, high = np.where(excess > 0, offset, low), np.where(excess > 0, high, offset)
        moved = offset + excess / (pulls * inverse**2).sum(axis=1, keepdims=True)
        offset = np.where((moved > low) & (moved < high), moved, (low + high) / 2)
    return limit_probabilities(pulls / np.maximum(loads + offset, smallest))


def fuse(prior: Probabilities, views: tuple[PeerView, ...], strength: PriorWeight) -> Probabilities:
    settings = study_config().fusion
    smallest = settings.smallest_probability
    start = smooth_prior(prior)
    answers = [limit_probabilities(view.answers) for view in views]
    maps = [view.shift[:, None] * view.label_map for view in views]
    shifted = any(np.ptp(view.shift) > 0 for view in views)
    found = start
    for _ in range(settings.iterations):
        pulls, loads = strength * start, np.zeros_like(start)
        for view, given, label_map in zip(views, answers, maps, strict=True):
            ratios = given / np.maximum(found @ label_map, smallest)
            pulls = pulls + view.weights[:, None] * found * (ratios @ label_map.T)
            loads = loads + np.outer(
                view.weights / np.maximum(found @ view.shift, smallest), view.shift
            )
        if shifted:
            found = _divide_on_simplex(np.maximum(pulls, smallest), loads)
        else:
            found = limit_probabilities(pulls / pulls.sum(axis=1, keepdims=True))
    return found
