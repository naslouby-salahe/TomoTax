import math

import numpy as np

from tomotax.config import study_config
from tomotax.core.fusion import limit_probabilities
from tomotax.runtime.logs import step
from tomotax.types import (
    ClassRatios,
    ClassShares,
    LabelMap,
    LogLoss,
    Probabilities,
    SampleWeights,
    SolverOption,
)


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
    if loss_and_slope(start)[0] - loss_and_slope(result.x)[0] <= settings.smallest_gain:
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
