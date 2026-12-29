import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tomotax.config import study_config
from tomotax.core.fusion import limit_probabilities
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassCount,
    ClassName,
    ClassRatios,
    ClassShares,
    ClassVector,
    CodeDistance,
    DataIntegrityError,
    FrozenRecord,
    ItemCount,
    LabelMap,
    LogLoss,
    MapRank,
    Probabilities,
    SampleWeights,
    ScoreMatrix,
    Share,
    SolverOption,
)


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


def _certain_flows(beliefs: Probabilities) -> SampleWeights:
    entropy = -np.sum(beliefs * np.log(beliefs), axis=1)
    weights: SampleWeights = np.maximum(1 - entropy / math.log(len(beliefs.T)), 0) ** 2
    return weights / max(np.sum(weights), study_config().fusion.smallest_probability)


@step
def estimate_shift(
    answers: Probabilities, label_map: LabelMap, beliefs: Probabilities
) -> ClassRatios:
    from scipy.optimize import minimize

    settings = study_config().label_shift
    if (
        not np.isfinite(answers).all()
        or not np.isfinite(beliefs).all()
        or not np.isfinite(label_map).all()
    ):
        raise DataIntegrityError("The label-shift inputs are not finite")
    given, believed = limit_probabilities(answers), limit_probabilities(beliefs)
    weights = _certain_flows(believed)

    def loss_and_slope(logs: ClassRatios) -> tuple[LogLoss, ClassRatios]:
        shifted = believed * np.exp(logs - logs.mean())
        totals = shifted.sum(axis=1)
        expected = shifted @ label_map
        losses = np.sum(given * np.log(given * totals[:, None] / expected), axis=1)
        pulls = 1 / totals[:, None] - (given / expected) @ label_map.T
        slope = np.sum(weights[:, None] * shifted * pulls, axis=0)
        penalty = settings.penalty * np.sum(logs**2) / 2
        average = np.sum(weights * losses) + penalty
        return (
            LogLoss(max(average, 0)),
            slope - slope.mean() + settings.penalty * logs,
        )

    start = np.zeros(len(label_map))
    limit = settings.largest_log_ratio
    result = minimize(
        loss_and_slope,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-limit, limit)] * len(start),
        options={SolverOption.MOST_ITERATIONS: settings.iterations},
    )
    if (
        not result.success
        or result.x is None
        or result.x.shape != start.shape
        or not np.isfinite(result.x).all()
        or np.any(np.abs(result.x) > limit)
    ):
        raise DataIntegrityError("The label-shift optimizer failed")
    initial_loss = loss_and_slope(start)[0]
    candidate_loss = loss_and_slope(result.x)[0]
    if initial_loss - candidate_loss <= settings.smallest_gain:
        return np.ones(len(start))
    ratios: ClassRatios = np.exp(result.x - np.mean(result.x))
    return ratios


def correct_prior(answers: Probabilities) -> Probabilities:
    settings = study_config().prior_correction
    given = limit_probabilities(answers)
    even = 1 / len(given.T)
    shares: ClassShares = np.full(len(given.T), even)
    corrected = given
    for _ in range(settings.iterations):
        weighted = given * (shares / even)
        corrected = weighted / weighted.sum(axis=1, keepdims=True)
        found: ClassShares = np.maximum(corrected.mean(axis=0), settings.smallest_share)
        found = found / np.sum(found)
        if np.linalg.norm(found - shares, ord=1) < settings.largest_change:
            break
        shares = found
    return corrected


class CodeStatistics(FrozenRecord):
    rank: MapRank
    smallest_distance: CodeDistance
    collisions: tuple[tuple[ClassName, ...], ...]


def code_statistics(label_maps: Sequence[LabelMap], classes: Sequence[ClassName]) -> CodeStatistics:
    tolerance = study_config().sites.rank_tolerance
    stacked = np.concatenate(label_maps, axis=1)
    codes = np.stack([label_map.argmax(axis=1) for label_map in label_maps], axis=1)
    differing = np.not_equal(codes[:, None], codes[None]).sum(axis=-1, dtype=np.int64)
    first, second = np.triu_indices(len(codes), k=1)
    groups: dict[tuple[np.int64, ...], list[ClassName]] = {}
    for name, row in zip(classes, range(len(codes)), strict=True):
        code = tuple(np.int64(codes.item(row, col)) for col in range(len(label_maps)))
        groups.setdefault(code, []).append(name)
    return CodeStatistics(
        collisions=tuple(tuple(names) for names in groups.values() if len(names) > 1),
        rank=MapRank(len(np.flatnonzero(np.linalg.svd(stacked, compute_uv=False) > tolerance))),
        smallest_distance=CodeDistance(np.min(differing[first, second]).item()),
    )


def _conditions(
    label_maps: Sequence[LabelMap], shifts: Sequence[ClassRatios], truth: ClassShares
) -> ScoreMatrix:
    rows: list[ScoreMatrix] = [np.ones((1, len(truth)))]
    for label_map, shift in zip(label_maps, shifts, strict=True):
        seen = truth @ shift
        largest_shift = np.max(shift)
        if seen > 0 and largest_shift > 0:
            shifted = shift[:, None] * label_map
            answer = truth @ shifted / seen
            rows.append((shifted - np.outer(shift, answer)).T / largest_shift)
    return np.concatenate(rows)


def recovery_gap(
    label_maps: Sequence[LabelMap], shifts: Sequence[ClassRatios], truth: ClassShares
) -> Share:
    from scipy.optimize import linprog

    conditions = _conditions(label_maps, shifts, truth)
    options = {SolverOption.FEASIBILITY: study_config().recovery.feasibility}
    largest = Share(0)
    for index, direction in enumerate(np.eye(len(truth))):
        found = linprog(
            -direction,
            None,
            None,
            conditions,
            np.zeros(len(conditions)),
            np.stack([-truth, 1 - truth], axis=1),
            method="highs",
            options=options,
        )
        if (
            not found.success
            or found.x is None
            or found.x.shape != truth.shape
            or not np.isfinite(found.x).all()
        ):
            raise DataIntegrityError("The recoverability linear program failed")
        largest = max(largest, Share(min(max(found.x.item(index), 0), 1)))
    return largest


def is_recovery_unique(
    label_maps: Sequence[LabelMap], shifts: Sequence[ClassRatios], truth: ClassShares
) -> bool:
    return recovery_gap(label_maps, shifts, truth) <= study_config().recovery.largest_gap


def count_recoverable_classes(
    label_maps: Sequence[LabelMap], shifts: Sequence[ClassRatios]
) -> ItemCount:
    return ItemCount(
        sum(
            is_recovery_unique(label_maps, shifts, certain)
            for certain in np.eye(len(label_maps[0]))
        )
    )
