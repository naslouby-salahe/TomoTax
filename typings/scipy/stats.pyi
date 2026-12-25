import numpy as np
from numpy.typing import NDArray

class WilcoxonResult:
    pvalue: np.float64

def rankdata(a: NDArray[np.float64]) -> NDArray[np.float64]: ...
def wilcoxon(x: NDArray[np.float64], *, method: str) -> WilcoxonResult: ...
