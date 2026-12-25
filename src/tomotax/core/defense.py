import numpy as np

from tomotax.config import study_config
from tomotax.core.fusion import PeerView, limit_probabilities, smooth_prior
from tomotax.types import Disagreements, Probabilities, SampleWeights, Share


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
