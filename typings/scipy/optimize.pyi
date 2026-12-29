from collections.abc import Callable, Mapping, Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from tomotax.types import SolverOption

class OptimizeResult:
    x: float

def minimize_scalar(
    fun: Callable[[np.float64], np.float64],
    *,
    bounds: tuple[float, float],
    method: Literal["bounded"],
) -> OptimizeResult: ...

class VectorResult:
    success: bool
    x: NDArray[np.float64] | None

class LinearProgramResult:
    success: bool
    x: NDArray[np.float64] | None

def minimize(
    fun: Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]],
    x0: NDArray[np.float64],
    *,
    jac: Literal[True],
    method: Literal["L-BFGS-B"],
    bounds: Sequence[tuple[float, float]],
    options: Mapping[str, float],
) -> VectorResult: ...
def linprog(
    c: NDArray[np.float64],
    upper_conditions: None,
    upper_limits: None,
    equal_conditions: NDArray[np.float64],
    equal_values: NDArray[np.float64],
    bounds: NDArray[np.float64],
    /,
    *,
    method: Literal["highs"],
    options: Mapping[SolverOption, float],
) -> LinearProgramResult: ...
