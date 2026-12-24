import numpy as np
import pytest

from tests.support.raw_data import write_hosts
from tests.support.workspace import change_study
from tomotax.datasets import sites
from tomotax.datasets.flows import FlowTable
from tomotax.datasets.prepare import prepare_dataset
from tomotax.datasets.sites import (
    Roles,
    SiteLayout,
    assign_roles,
    choose_labeled,
    draw_sites,
    identify_flows,
    without_repeats,
)
from tomotax.types import DataIntegrityError, Dataset, FlowIdentity, FlowMatrix, LabelCount, Seed

LAYOUT = SiteLayout(dataset=Dataset.TON_IOT, labels=LabelCount(5), seed=Seed(0))


def _rows(flows: FlowMatrix) -> set[bytes]:
    return {flows[index : index + 1].tobytes() for index in range(len(flows))}


def test_no_flow_appears_in_two_roles_even_when_the_raw_data_repeat_it() -> None:
    write_hosts(50, copies=3)
    table = prepare_dataset(Dataset.TON_IOT)
    identity = identify_flows(table)
    roles = assign_roles(table, identity, LAYOUT)
    owned = [set(identity[rows]) for rows in (roles.peers, roles.recipient, roles.test)]
    assert all(owned)
    assert not owned[0] & owned[1]
    assert not owned[0] & owned[2]
    assert not owned[1] & owned[2]


def test_scaled_test_flows_appear_in_no_training_set() -> None:
    write_hosts(60, copies=2)
    draw = draw_sites(LAYOUT)
    test = _rows(draw.test.flows)
    recipient = draw.federation.recipient
    labeled, unlabeled = _rows(recipient.labeled), _rows(recipient.unlabeled)
    assert not labeled & unlabeled
    assert len(labeled) == len(recipient.labeled) == 50
    for training in (labeled, unlabeled, *(_rows(peer.flows) for peer in draw.federation.peers)):
        assert training
        assert not test & training


def test_the_test_flows_change_neither_scaling_nor_categories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_hosts(60)
    first = draw_sites(LAYOUT).federation
    table = prepare_dataset(Dataset.TON_IOT)
    roles = assign_roles(table, identify_flows(table), LAYOUT)
    measures, categories = table.measures.copy(), table.categories.copy()
    measures[roles.test] = 1e6 + np.arange(len(roles.test))[:, None]
    categories[roles.test] = 0
    changed = FlowTable(table.names, measures, categories, table.classes, table.origins)

    def changed_table(_dataset: Dataset) -> FlowTable:
        return changed

    def fixed_roles(_table: FlowTable, _identity: FlowIdentity, _layout: SiteLayout) -> Roles:
        return roles

    monkeypatch.setattr(sites, "prepare_dataset", changed_table)
    monkeypatch.setattr(sites, "assign_roles", fixed_roles)
    second = draw_sites(LAYOUT).federation
    np.testing.assert_array_equal(first.recipient.labeled, second.recipient.labeled)
    for one, other in zip(first.peers, second.peers, strict=True):
        np.testing.assert_array_equal(one.flows, other.flows)


def test_every_site_removes_only_its_own_repeats() -> None:
    identity = np.array([0, 0, 1, 1, 2])
    labels = np.array([0, 0, 0, 1, 1])
    kept = without_repeats(np.array([0, 1, 2, 3, 4]), identity, labels)
    assert kept.tolist() == [0, 2, 3, 4]
    assert without_repeats(np.array([1, 4]), identity, labels).tolist() == [1, 4]


def test_peers_do_not_depend_on_the_number_of_labels_of_the_recipient() -> None:
    write_hosts(60)
    few = draw_sites(LAYOUT)
    many = draw_sites(LAYOUT.model_copy(update={"labels": LabelCount(8)}))
    for one, other in zip(few.hidden.peer_classes, many.hidden.peer_classes, strict=True):
        np.testing.assert_array_equal(one, other)
    np.testing.assert_array_equal(few.test.classes, many.test.classes)


def test_every_class_gets_the_requested_number_of_labels() -> None:
    write_hosts(60)
    draw = draw_sites(LAYOUT)
    assert np.bincount(draw.federation.recipient.classes).tolist() == [5] * 10
    assert draw.federation.classes[draw.federation.benign] == "normal"
    assert [draw.federation.classes[item] for item in draw.federation.critical] == [
        "backdoor",
        "ransomware",
    ]


def test_too_few_flows_of_a_class_stop_the_draw() -> None:
    write_hosts(20)
    with pytest.raises(DataIntegrityError, match="recipient has too few"):
        draw_sites(LAYOUT)
    write_hosts(1)
    with pytest.raises(DataIntegrityError, match="too few flows of class"):
        draw_sites(LAYOUT)


def test_site_sizes_are_limited() -> None:
    write_hosts(60)
    change_study("sites", "largest_peer", value=40)
    change_study("sites", "most_unlabeled_flows", value=30)
    draw = draw_sites(LAYOUT)
    assert {len(peer.flows) for peer in draw.federation.peers} == {40}
    assert len(draw.federation.recipient.unlabeled) == 30
    table = prepare_dataset(Dataset.TON_IOT)
    chosen = choose_labeled(table, np.arange(600), LAYOUT)
    assert not set(chosen.labeled) & set(chosen.unlabeled)
