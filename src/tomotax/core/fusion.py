from dataclasses import dataclass
from typing import Protocol

import numpy as np

from tomotax.config import study_config
from tomotax.types import (
    ClassRatios,
    Disagreements,
    FusionMode,
    LabelMap,
    PriorWeight,
    Probabilities,
    SampleWeights,
    ScoreMatrix,
    Share,
    Spread,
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


def divide_on_simplex(pulls: ScoreMatrix, loads: ScoreMatrix) -> Probabilities:
    smallest = study_config().fusion.smallest_denominator
    loads = loads - loads.min(axis=1, keepdims=True)
    total = pulls.sum(axis=1, keepdims=True)
    at_lightest = np.take_along_axis(pulls, loads.argmin(axis=1)[:, None], axis=1)
    low = np.maximum(at_lightest, total - loads.max(axis=1, keepdims=True))
    high = total
    tolerance = len(pulls.T) * np.finfo(float).eps
    offset = (low + high) / 2
    for _ in range(study_config().fusion.newton_steps):
        inverse = 1 / np.maximum(loads + offset, smallest)
        excess = (pulls * inverse).sum(axis=1, keepdims=True) - 1
        if np.max(np.abs(excess), initial=0.0) <= tolerance:
            break
        low, high = np.where(excess > 0, offset, low), np.where(excess > 0, high, offset)
        moved = offset + excess / (pulls * inverse**2).sum(axis=1, keepdims=True)
        offset = np.where((moved >= low) & (moved <= high), moved, (low + high) / 2)
    return limit_probabilities(pulls / np.maximum(loads + offset, smallest))


@dataclass(frozen=True, slots=True)
class _PreparedView:
    view: PeerView
    given: Probabilities
    label_map: LabelMap


@dataclass(frozen=True, slots=True)
class _StepState:
    prior_pull: ScoreMatrix
    prepared: tuple[_PreparedView, ...]
    mode: FusionMode
    shift_range: Spread


def _shifted_loads(
    found: Probabilities,
    prepared: tuple[_PreparedView, ...],
    row_weights: tuple[SampleWeights, ...],
) -> ScoreMatrix:
    smallest = study_config().fusion.smallest_probability
    loads = np.zeros_like(found)
    for item, weights in zip(prepared, row_weights, strict=True):
        ratios = weights / np.maximum(found @ item.view.shift, smallest)
        loads = loads + np.outer(ratios, item.view.shift)
    return loads


def _update_step(found: Probabilities, state: _StepState) -> Probabilities:
    settings = study_config().fusion
    smallest = settings.smallest_probability
    scale_sq = settings.cauchy_scale**2
    pulls = state.prior_pull
    row_weights: list[SampleWeights] = []
    for item in state.prepared:
        expected = np.maximum(found @ item.label_map, smallest)
        ratios = item.given / expected
        weights = item.view.weights
        if state.mode is FusionMode.CAUCHY:
            denominator = np.maximum(found @ item.view.shift, smallest)[:, None]
            divergence = np.maximum(np.sum(item.given * np.log(ratios * denominator), axis=1), 0)
            weights = weights / (2 * (1 + divergence / scale_sq))
        pulls = pulls + weights[:, None] * found * (ratios @ item.label_map.T)
        row_weights.append(weights)
    if state.shift_range > 0:
        loads = _shifted_loads(found, state.prepared, tuple(row_weights))
        return divide_on_simplex(np.maximum(pulls, smallest), loads)
    return limit_probabilities(pulls / pulls.sum(axis=1, keepdims=True))


def _run_fusion(
    prior: Probabilities,
    views: tuple[PeerView, ...],
    strength: PriorWeight,
    mode: FusionMode,
) -> Probabilities:
    start = smooth_prior(prior)
    state = _StepState(
        prior_pull=strength * start,
        prepared=tuple(
            _PreparedView(
                view, limit_probabilities(view.answers), view.shift[:, None] * view.label_map
            )
            for view in views
        ),
        mode=mode,
        shift_range=Spread(max((np.ptp(view.shift) for view in views), default=0)),
    )
    found = start
    for _ in range(study_config().fusion.iterations):
        found = _update_step(found, state)
    return found


def fuse(prior: Probabilities, views: tuple[PeerView, ...], strength: PriorWeight) -> Probabilities:
    return _run_fusion(prior, views, strength, FusionMode.STANDARD)


def fuse_cauchy(
    prior: Probabilities, views: tuple[PeerView, ...], strength: PriorWeight
) -> Probabilities:
    return _run_fusion(prior, views, strength, FusionMode.CAUCHY)


def informative_weight(
    answers: Probabilities, by_class: Probabilities, on_average: Probabilities
) -> Share:
    settings = study_config().defense
    unexplained = np.sum((answers - by_class) ** 2)
    spread = np.sum((answers - on_average) ** 2)
    gain = (spread - unexplained) / max(spread, settings.smallest_spread)
    return Share(gain if gain >= settings.smallest_weight else 0)


def disagreement(prior: Probabilities, view: PeerView) -> Disagreements:
    start, given = smooth_prior(prior), limit_probabilities(view.answers)
    expected = start @ (view.shift[:, None] * view.label_map) / (start @ view.shift)[:, None]
    return np.maximum(np.sum(given * np.log(given / expected), axis=1), 0)


def usual_disagreement(held_out: Disagreements) -> Disagreements:
    settings = study_config().defense
    share = (
        settings.small_sample_share
        if len(held_out) < settings.small_sample_cutoff
        else settings.usual_share
    )
    usual = np.quantile(held_out, share, keepdims=True)
    return np.maximum(usual, settings.smallest_limit)


def check_against_own_model(
    prior: Probabilities, view: PeerView, limit: Disagreements
) -> SampleWeights:
    found = np.maximum(disagreement(prior, view), limit)
    return view.weights * limit / found
