import numpy as np
from numpy.typing import NDArray

def roc_curve(
    y_true: NDArray[np.bool_], y_score: NDArray[np.float64], *, drop_intermediate: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
def precision_recall_curve(
    y_true: NDArray[np.bool_], y_score: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
