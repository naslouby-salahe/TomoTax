from collections.abc import Callable
from typing import Literal

import numpy as np

class OptimizeResult:
    x: float

def minimize_scalar(
    fun: Callable[[np.float64], np.float64],
    *,
    bounds: tuple[float, float],
    method: Literal["bounded"],
) -> OptimizeResult: ...
