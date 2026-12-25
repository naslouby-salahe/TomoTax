import numpy as np

from tests.support.peers import answer
from tomotax.core.label_shift import estimate_shift

LABEL_MAP = np.array([[0.9, 0.1, 0.0], [0.1, 0.8, 0.1], [0.05, 0.05, 0.9]])


def _beliefs() -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    classes = np.arange(600) % 3
    noise = np.random.default_rng(1).dirichlet(np.ones(3), 600)
    return 0.7 * np.eye(3)[classes] + 0.3 * noise


def test_equal_class_mixes_leave_the_ratios_at_one() -> None:
    beliefs = _beliefs()
    np.testing.assert_array_equal(
        estimate_shift(answer(beliefs, LABEL_MAP, np.ones(3)), LABEL_MAP, beliefs), 1
    )


def test_a_skewed_peer_is_detected_with_the_right_order() -> None:
    beliefs, true = _beliefs(), np.array([0.1, 1.0, 10.0])
    found = estimate_shift(answer(beliefs, LABEL_MAP, true), LABEL_MAP, beliefs)
    assert np.all(np.diff(found) > 0)
    np.testing.assert_allclose(np.log(found).mean(), 0, atol=1e-9)


def test_even_beliefs_carry_no_information() -> None:
    even = np.full((9, 3), 1 / 3)
    np.testing.assert_array_equal(estimate_shift(np.eye(3)[[0] * 9], LABEL_MAP, even), 1)
