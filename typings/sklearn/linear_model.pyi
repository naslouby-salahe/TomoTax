import numpy as np
from numpy.typing import NDArray

class LogisticRegression:
    def __init__(self, *, alpha: float, max_iter: int) -> None: ...
    def fit(self, X: NDArray[np.float64], y: NDArray[np.int64]) -> LogisticRegression: ...  # noqa: N803
    def decision_function(self, X: NDArray[np.float64]) -> NDArray[np.float64]: ...  # noqa: N803
    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]: ...  # noqa: N803
