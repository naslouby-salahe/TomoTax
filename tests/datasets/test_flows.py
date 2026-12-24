import numpy as np

from tomotax.datasets.flows import compress, number_names


def test_compression_keeps_signs_and_replaces_impossible_values() -> None:
    packed = compress(np.array([[-1.0, 0.0, 1.0, np.nan, np.inf]]))
    np.testing.assert_allclose(packed, [[-np.log(2), 0, np.log(2), 0, 0]], rtol=1e-6)
    assert packed.dtype == np.float32


def test_names_are_sorted_and_numbered() -> None:
    found = number_names(np.array(["b", "a", "b"]))
    assert found.names == ("a", "b")
    assert found.numbers.tolist() == [1, 0, 1]
