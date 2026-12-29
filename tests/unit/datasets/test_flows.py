import numpy as np
import pytest

from tests.support.raw_data import write_hosts
from tests.support.workspace import change_study
from tomotax.datasets.flows import (
    FlowNames,
    FlowTable,
    SiteSummary,
    category_coverage,
    combine_summaries,
    compress,
    identify_rows,
    number_names,
    scaling_traffic,
    summarize_site,
)
from tomotax.datasets.prepare import prepare_dataset
from tomotax.types import ClassName, Dataset, FeatureName, FlowCount, InvalidValueError, OriginName


def test_compression_keeps_signs_and_replaces_impossible_values() -> None:
    packed = compress(np.array([[-1.0, 0.0, 1.0, np.nan, np.inf]]))
    np.testing.assert_allclose(packed, [[-np.log(2), 0, np.log(2), 0, 0]], rtol=1e-6)
    assert packed.dtype == np.float32


def test_names_are_sorted_and_numbered() -> None:
    found = number_names(np.array(["b", "a", "b"]))
    assert found.names == ("a", "b")
    assert found.numbers.tolist() == [1, 0, 1]


def test_equal_rows_share_one_number() -> None:
    found = identify_rows(np.array([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]]))
    assert found[0] == found[2] != found[1]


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
            for array in (np.int64(site.flows), site.mean, site.centred_squares, *site.value_counts)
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


def test_site_boundaries_do_not_change_which_nearly_constant_columns_survive() -> None:
    data = np.tile(np.array([13.12345, 35.567, 70.531], dtype=np.float32), (8192, 1))
    data[:1024, 1:] = np.nextafter(data[:1024, 1:], np.float32(np.inf))
    table = FlowTable(
        measures=data,
        categories=np.empty((len(data), 0), dtype=np.int64),
        names=FlowNames(
            measures=tuple(map(FeatureName, ("constant", "small", "larger"))),
            categories=(),
            classes=(ClassName("single"),),
            origins=(OriginName("synthetic"),),
        ),
        classes=np.zeros(len(data), dtype=np.int64),
        origins=np.zeros(len(data), dtype=np.int64),
    )
    expected = data.astype(np.float64).std(axis=0)
    rows = np.arange(len(data))
    for parts in (1, 3, 8, 17):
        sites = [summarize_site(table, chunk) for chunk in np.array_split(rows, parts)]
        scaler = combine_summaries(sites)
        np.testing.assert_allclose(scaler.spread, expected, atol=1e-14, rtol=1e-8)
        assert scaler.apply(table, rows).shape == (len(data), 2)


def test_an_empty_site_contributes_no_mass() -> None:
    write_hosts(20)
    table = prepare_dataset(Dataset.TON_IOT)
    empty = summarize_site(table, np.arange(0))
    other = summarize_site(table, np.arange(100))
    with pytest.raises(InvalidValueError, match="training row"):
        combine_summaries([empty])
    np.testing.assert_array_equal(
        combine_summaries([empty, other]).spread, combine_summaries([other]).spread
    )
