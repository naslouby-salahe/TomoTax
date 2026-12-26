import numpy as np

from tests.support.raw_data import write_hosts
from tests.support.workspace import change_study
from tomotax.datasets.prepare import prepare_dataset
from tomotax.datasets.scaling import (
    SiteSummary,
    category_coverage,
    combine_summaries,
    scaling_traffic,
    summarize_site,
)
from tomotax.types import Dataset, FlowCount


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


def test_extreme_values_are_compressed_but_stay_distinct() -> None:
    write_hosts(20)
    change_study("sites", "largest_linear_value", value=0.5)
    table = prepare_dataset(Dataset.TON_IOT)
    rows = np.arange(200)
    scaler = combine_summaries([summarize_site(table, rows)])
    compressed = scaler.apply(table, rows)
    change_study("sites", "largest_linear_value", value=1000)
    linear = scaler.apply(table, rows)
    extreme = np.abs(linear) > 0.5
    assert extreme.any()
    np.testing.assert_array_equal(compressed[~extreme], linear[~extreme])
    np.testing.assert_allclose(
        np.abs(compressed[extreme]), 0.5 + np.log1p(np.abs(linear[extreme]) - 0.5), rtol=1e-5
    )
    for column in range(len(linear.T)):
        kept = np.unique(linear[:, column])
        assert len(np.unique(compressed[:, column])) == len(kept)


def test_scaling_counts_each_peer_upload_and_each_scaler_copy() -> None:
    write_hosts(20)
    table = prepare_dataset(Dataset.TON_IOT)
    recipient, *peers = [summarize_site(table, rows) for rows in np.array_split(np.arange(150), 3)]
    scaler = combine_summaries([recipient, *peers])
    messages = [
        b"".join(
            array.tobytes()
            for array in (np.int64(site.flows), site.totals, site.squares, *site.value_counts)
        )
        for site in peers
    ]
    reply = b"".join(
        array.tobytes() for array in (scaler.centre, scaler.spread, *scaler.kept_values)
    )
    assert scaling_traffic(peers, scaler) * 1024 == len(b"".join(messages) + reply * 2)


def test_only_locally_kept_cells_lost_to_peer_categories_count() -> None:
    change_study("sites", "categories_kept", value=2)
    empty = np.empty(0)
    recipient = SiteSummary(FlowCount(10), empty, empty, (np.array([5, 4, 1]), np.array([5, 5])))
    peer = SiteSummary(FlowCount(20), empty, empty, (np.array([0, 0, 20]), np.array([0, 20])))
    local = category_coverage(recipient, combine_summaries([recipient]))
    mixed = category_coverage(recipient, combine_summaries([recipient, peer]))
    assert local.retained_locally == mixed.retained_locally == 19
    assert local.displaced == 0
    assert mixed.displaced == 4
