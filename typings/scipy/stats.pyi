from collections.abc import Callable
from typing import Literal

import numpy as np
from numpy.typing import NDArray

class WilcoxonResult:
    pvalue: np.float64

def rankdata(a: NDArray[np.float64]) -> NDArray[np.float64]: ...
def wilcoxon(x: NDArray[np.float64], *, method: str) -> WilcoxonResult: ...

class PermutationTestResult:
    pvalue: float

def permutation_test(
    data: tuple[NDArray[np.float64]],
    statistic: Callable[[NDArray[np.float64]], np.float64],
    *,
    permutation_type: Literal["independent", "samples", "pairings"] = ...,
    alternative: Literal["less", "greater", "two-sided"] = ...,
    n_resamples: int = ...,
    rng: int = ...,
) -> PermutationTestResult: ...
