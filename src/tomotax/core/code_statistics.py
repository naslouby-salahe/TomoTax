from collections.abc import Sequence

import numpy as np

from tomotax.config import study_config
from tomotax.types import CodeDistance, FrozenRecord, LabelMap, MapRank


class CodeStatistics(FrozenRecord):
    rank: MapRank
    smallest_distance: CodeDistance


def code_statistics(label_maps: Sequence[LabelMap]) -> CodeStatistics:
    tolerance = study_config().sites.rank_tolerance
    stacked = np.concatenate(label_maps, axis=1)
    codes = np.stack([label_map.argmax(axis=1) for label_map in label_maps], axis=1)
    differing = np.not_equal(codes[:, None], codes[None]).sum(axis=-1, dtype=np.int64)
    first, second = np.triu_indices(len(codes), k=1)
    return CodeStatistics(
        rank=MapRank(len(np.flatnonzero(np.linalg.svd(stacked, compute_uv=False) > tolerance))),
        smallest_distance=CodeDistance(np.min(differing[first, second]).item()),
    )
