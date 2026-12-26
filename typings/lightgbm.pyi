from collections.abc import Callable, Mapping

import numpy as np
from numpy.typing import NDArray

class Dataset:
    def __init__(
        self,
        data: NDArray[np.float32],
        label: NDArray[np.int64],
        weight: NDArray[np.float64] | None = None,
    ) -> None: ...

class Booster:
    def predict(self, data: NDArray[np.float32], *, num_threads: int) -> NDArray[np.float64]: ...
    def model_to_string(self) -> str: ...

type Objective = Callable[
    [NDArray[np.float64], Dataset], tuple[NDArray[np.float64], NDArray[np.float64]]
]

def train(
    params: Mapping[str, str | int | float | bool | Objective],
    train_set: Dataset,
    num_boost_round: int,
) -> Booster: ...
