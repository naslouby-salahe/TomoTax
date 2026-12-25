from collections.abc import Callable, Mapping, Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

class OptimizeResult:
    x: float

def minimize_scalar(
    fun: Callable[[np.float64], np.float64],
    *,
    bounds: tuple[float, float],
    method: Literal["bounded"],
) -> OptimizeResult: ...

class VectorResult:
    x: NDArray[np.float64]

def minimize(
    fun: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    x0: NDArray[np.float64],
    *,
    jac: Literal[True],
    method: Literal["L-BFGS-B"],
    bounds: Sequence[tuple[float, float]],
    options: Mapping[str, float],
) -> VectorResult: ...
