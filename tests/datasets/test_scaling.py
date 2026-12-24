import numpy as np

from tests.support.raw_data import write_hosts
from tests.support.workspace import change_study
from tomotax.datasets.prepare import prepare_dataset
from tomotax.datasets.scaling import combine_summaries, summarize_site
from tomotax.types import Dataset


def test_combined_summaries_scale_like_the_pooled_rows() -> None:
    write_hosts(20)
    table = prepare_dataset(Dataset.TON_IOT)
    sites = np.array_split(np.arange(150), [30, 70])
    scaled = combine_summaries([summarize_site(table, rows) for rows in sites]).apply(
        table, np.arange(150)
    )
    np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(scaled.std(axis=0), 1, atol=1e-4)
    assert scaled.dtype == np.float32


def test_only_the_most_common_values_of_a_category_are_kept() -> None:
    write_hosts(20)
    change_study("sites", "categories_kept", value=1)
    table = prepare_dataset(Dataset.TON_IOT)
    rows = np.flatnonzero(table.classes < 3)
    scaler = combine_summaries([summarize_site(table, rows)])
    assert [len(kept) for kept in scaler.kept_values] == [1, 1, 1]


def test_scaled_values_are_limited() -> None:
    write_hosts(20)
    change_study("sites", "largest_scaled_value", value=0.5)
    table = prepare_dataset(Dataset.TON_IOT)
    rows = np.arange(200)
    scaled = combine_summaries([summarize_site(table, rows)]).apply(table, rows)
    assert np.abs(scaled).max() == 0.5
