import numpy as np
import pytest

from tests.support.raw_data import recorded_flow, write_hosts, write_recording, write_recordings
from tests.support.workspace import change_study
from tomotax.datasets import sites
from tomotax.datasets.flows import FlowTable
from tomotax.datasets.prepare import prepare_dataset
from tomotax.datasets.sites import (
    Roles,
    SiteLayout,
    assign_roles,
    choose_labeled,
    choose_test_recordings,
    draw_sites,
    identify_flows,
    without_repeats,
)
from tomotax.types import (
    DataIntegrityError,
    Dataset,
    FlowIdentity,
    FlowMatrix,
    LabelCount,
    Seed,
    SiteCount,
)

LAYOUT = SiteLayout(dataset=Dataset.TON_IOT, labels=LabelCount(5), seed=Seed(0), peers=SiteCount(4))
RECORDED = LAYOUT.model_copy(update={"dataset": Dataset.CICIOT})


def _rows(flows: FlowMatrix) -> set[bytes]:
    return {flows[index : index + 1].tobytes() for index in range(len(flows))}


def _write_repeated_flows(layout: SiteLayout) -> None:
    if layout.dataset is Dataset.TON_IOT:
        write_hosts(60, copies=3)
        return
    write_recordings()
    shared = [recorded_flow(1, 0, number) for number in range(30)]
    for recording in range(3):
        own = [recorded_flow(1, recording + 1, number) for number in range(30, 60)]
        write_recording("DDoS-ICMP_Flood", recording, [*shared, *own])
    change_study("datasets", "ciciot", "flows", value=13 * 120 + 60)


@pytest.mark.parametrize("layout", [LAYOUT, RECORDED])
def test_no_flow_appears_in_two_roles_even_when_the_raw_data_repeat_it(layout: SiteLayout) -> None:
    _write_repeated_flows(layout)
    table = prepare_dataset(layout.dataset)
    identity = identify_flows(table)
    assert len(np.unique(identity)) < len(identity)
    roles = assign_roles(table, identity, layout)
    owned = [set(identity[rows]) for rows in (roles.peers, roles.recipient, roles.test)]
    assert all(owned)
    assert not owned[0] & owned[1]
    assert not owned[0] & owned[2]
    assert not owned[1] & owned[2]


@pytest.mark.parametrize("layout", [LAYOUT, RECORDED])
def test_scaled_test_flows_appear_in_no_training_set(layout: SiteLayout) -> None:
    _write_repeated_flows(layout)
    draw = draw_sites(layout)
    test = _rows(draw.test.flows)
    recipient = draw.federation.recipient
    labeled, unlabeled = _rows(recipient.labeled), _rows(recipient.unlabeled)
    assert not labeled & unlabeled
    assert len(labeled) == len(recipient.labeled) == 5 * len(draw.federation.classes)
    for training in (labeled, unlabeled, *(_rows(peer.flows) for peer in draw.federation.peers)):
        assert training
        assert not test & training


@pytest.mark.parametrize("layout", [LAYOUT, RECORDED])
def test_the_test_flows_change_neither_scaling_nor_categories(
    monkeypatch: pytest.MonkeyPatch, layout: SiteLayout
) -> None:
    _write_repeated_flows(layout)
    first = draw_sites(layout).federation
    table = prepare_dataset(layout.dataset)
    roles = assign_roles(table, identify_flows(table), layout)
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
    second = draw_sites(layout).federation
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


def test_no_recording_is_used_for_both_training_and_testing() -> None:
    _write_repeated_flows(RECORDED)
    table = prepare_dataset(Dataset.CICIOT)
    roles = assign_roles(table, identify_flows(table), RECORDED)
    training = np.concatenate([roles.peers, roles.recipient])
    tested = set(table.origins[roles.test])
    assert not tested & set(table.origins[training])
    assert tested == set(choose_test_recordings(table, RECORDED))
    assert len(tested) == 13
    for rows in (roles.peers, roles.recipient, roles.test):
        assert set(table.classes[rows]) == set(range(13))


def test_flows_per_class_are_limited_on_each_side_and_shared_out() -> None:
    write_recordings()
    change_study("datasets", "ciciot", "most_flows_per_class", value=50)
    change_study("datasets", "ciciot", "recordings", "most_test_flows_per_class", value=15)
    table = prepare_dataset(Dataset.CICIOT)
    roles = assign_roles(table, identify_flows(table), RECORDED)
    counts = [np.bincount(table.classes[rows]).tolist() for rows in (roles.peers, roles.recipient)]
    assert counts == [[36] * 13, [14] * 13]
    assert np.bincount(table.classes[roles.test]).tolist() == [15] * 13


@pytest.mark.parametrize(("recordings", "tested"), [(2, 1), (4, 1), (5, 2)])
def test_every_class_keeps_recordings_on_both_sides(recordings: int, tested: int) -> None:
    write_recordings(2, recordings=recordings)
    table = prepare_dataset(Dataset.CICIOT)
    assert len(choose_test_recordings(table, RECORDED)) == 13 * tested


def test_a_large_test_share_still_leaves_a_training_recording() -> None:
    write_recordings(2, recordings=2)
    change_study("datasets", "ciciot", "recordings", "test_share", value=1)
    table = prepare_dataset(Dataset.CICIOT)
    assert len(choose_test_recordings(table, RECORDED)) == 13


def test_a_class_with_one_recording_cannot_be_split() -> None:
    write_recordings(20, recordings=1)
    with pytest.raises(DataIntegrityError, match="two recordings of class Benign_Final and has 1"):
        draw_sites(RECORDED)


def test_too_few_recorded_flows_of_a_class_stop_the_draw() -> None:
    write_recordings(1, recordings=2)
    with pytest.raises(DataIntegrityError, match="too few flows of class Benign_Final in ciciot"):
        draw_sites(RECORDED)
    write_recordings(5, recordings=3)
    with pytest.raises(DataIntegrityError, match="recipient has too few"):
        draw_sites(RECORDED)


def test_peers_know_only_their_groups_of_recorded_classes() -> None:
    write_recordings()
    draw = draw_sites(RECORDED)
    names = draw.federation.classes
    assert [names[item] for item in draw.federation.critical] == [
        "Mirai-greeth_flood",
        "Mirai-greip_flood",
        "Mirai-udpplain",
    ]
    assert names[draw.federation.benign] == "Benign_Final"
    assert [peer.group_count for peer in draw.federation.peers] == [5, 4, 2, 4]
    hidden = zip(draw.hidden.label_maps, draw.hidden.peer_classes, strict=True)
    for peer, (label_map, classes) in zip(draw.federation.peers, hidden, strict=True):
        np.testing.assert_array_equal(peer.groups, label_map.argmax(axis=1)[classes])


def test_more_peers_reuse_the_views_and_share_the_same_flows() -> None:
    write_hosts(60)
    few, many = draw_sites(LAYOUT), draw_sites(LAYOUT.model_copy(update={"peers": SiteCount(8)}))
    names = [peer.name for peer in many.federation.peers]
    assert names == [peer.name for peer in few.federation.peers] * 2
    np.testing.assert_array_equal(
        few.federation.recipient.classes, many.federation.recipient.classes
    )
    np.testing.assert_array_equal(few.test.classes, many.test.classes)
    counts = [sum(len(peer.flows) for peer in draw.federation.peers) for draw in (few, many)]
    assert counts[0] == counts[1]
    assert LAYOUT.has_usual_peers()
