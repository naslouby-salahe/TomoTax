from collections.abc import Sequence

import numpy as np

from tomotax.config import study_config
from tomotax.types import (
    ClassRatios,
    ClassShares,
    ItemCount,
    LabelMap,
    ScoreMatrix,
    Share,
    SolverOption,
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
        if not found.success or found.x is None:
            continue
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
