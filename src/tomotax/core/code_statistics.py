from collections.abc import Sequence

import numpy as np

from tomotax.config import study_config
from tomotax.types import ClassName, CodeDistance, FrozenRecord, LabelMap, MapRank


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
