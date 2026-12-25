import numpy as np

from tomotax.core.fusion import PeerView
from tomotax.types import ClassRatios, LabelMap, Probabilities


def answer(truth: Probabilities, label_map: LabelMap, shift: ClassRatios) -> Probabilities:
    return truth @ (shift[:, None] * label_map) / (truth @ shift)[:, None]


def view_of(
    truth: Probabilities, label_map: LabelMap, shift: ClassRatios | None = None
) -> PeerView:
    ratios = np.ones(len(label_map)) if shift is None else shift
    return PeerView(answer(truth, label_map, ratios), label_map, ratios, np.ones(len(truth)))


FIRST_SPLIT = np.array([[0.95, 0.05], [0.05, 0.95], [0.05, 0.95]])
SECOND_SPLIT = np.array([[0.95, 0.05], [0.95, 0.05], [0.05, 0.95]])
