import numpy as np
import pytest

from tests.support.layouts import standard_layout
from tests.support.raw_data import (
    recorded_flow,
    write_capture,
    write_devices,
    write_edge,
    write_hosts,
    write_recording,
    write_recordings,
)
from tests.support.workspace import change_study
from tomotax.datasets import sites
from tomotax.datasets.flows import FlowTable
from tomotax.datasets.prepare import prepare_dataset
from tomotax.datasets.sites import (
    GuardedHoldout,
    HeldOutFlows,
    Prevalence,
    Roles,
    SiteLayout,
    assign_roles,
    choose_labeled,
    choose_recipient,
    choose_test_recordings,
    draw_sites,
    guard_scaled_test,
    identify_flows,
    peer_device_views,
    reach_benign_share,
    site_layout,
    without_repeats,
)
from tomotax.types import (
    ClassIndex,
    ClassName,
    ConditionName,
    ConfigurationError,
    DataIntegrityError,
    Dataset,
    FlowCount,
    FlowIdentity,
    FlowMatrix,
    LabelCount,
    OriginName,
    RowIndices,
    Seed,
    Share,
    SiteCount,
)
from tomotax.types import TestExclusions as ExclusionCounts

LAYOUT = standard_layout()
RECORDED = LAYOUT.model_copy(update={"dataset": Dataset.CICIOT})
EDGE_LAYOUT = LAYOUT.model_copy(update={"dataset": Dataset.EDGE_IIOT})
DEVICE_LAYOUT = LAYOUT.model_copy(update={"dataset": Dataset.NBAIOT, "peers": SiteCount(6)})
EVERY_DEVICE = DEVICE_LAYOUT.model_copy(update={"peers": SiteCount(8)})
DEVICES = ("Danmini_Doorbell", "Ecobee_Thermostat", "Philips_B120N10_Baby_Monitor")


def _rows(flows: FlowMatrix) -> set[bytes]:
    return {flows[index : index + 1].tobytes() for index in range(len(flows))}


def test_scaled_holdout_excludes_training_matches_and_duplicate_input_class_pairs() -> None:
    training = (np.array([[0], [1]], dtype=np.float32),)
    test = HeldOutFlows(
        np.array([[-0.0], [2], [2], [2], [3]], dtype=np.float32),
        np.array([0, 1, 1, 2, 0]),
    )
    names = tuple(map(ClassName, ("normal", "attack", "other")))
    guarded = guard_scaled_test(training, test, np.array([10, 11, 12, 13, 14]), names)
    np.testing.assert_array_equal(guarded.rows, [11, 13, 14])
    np.testing.assert_array_equal(guarded.test.classes, [1, 2, 0])
    assert guarded.exclusions.training_overlap == 1
    assert guarded.exclusions.repeated_input_class == 1


def test_scaled_holdout_rejects_loss_of_an_entire_class() -> None:
    training = (np.array([[0]], dtype=np.float32),)
    test = HeldOutFlows(np.array([[0], [1]], dtype=np.float32), np.array([1, 0]))
    with pytest.raises(DataIntegrityError, match="removed every flow"):
        guard_scaled_test(training, test, np.array([2, 3]), tuple(map(ClassName, ("a", "b"))))


def test_scaled_holdout_distinguishes_adjacent_floats_and_rejects_nonfinite_inputs() -> None:
    training = (np.array([[1]], dtype=np.float32),)
    test = HeldOutFlows(np.array([[1.0000001192092896], [2]], dtype=np.float32), np.array([0, 1]))
    names = tuple(map(ClassName, ("a", "b")))
    guarded = guard_scaled_test(training, test, np.array([2, 3]), names)
    np.testing.assert_array_equal(guarded.rows, [2, 3])
    bad = HeldOutFlows(np.array([[np.inf], [2]], dtype=np.float32), np.array([0, 1]))
    with pytest.raises(DataIntegrityError, match="finite float32"):
        guard_scaled_test(training, bad, np.array([2, 3]), names)
    with pytest.raises(DataIntegrityError, match="must align"):
        guard_scaled_test(training, test, np.array([2]), names)


def test_scaled_holdout_allows_classes_missing_before_filtering() -> None:
    training = (np.array([[0]], dtype=np.float32),)
    test = HeldOutFlows(np.array([[1]], dtype=np.float32), np.array([0]))
    guarded = guard_scaled_test(training, test, np.array([3]), tuple(map(ClassName, ("a", "b"))))
    np.testing.assert_array_equal(guarded.rows, [3])


def test_filtered_test_rows_change_partition_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(60)
    original = guard_scaled_test
    baseline = draw_sites(LAYOUT)

    def remove_one(
        training: tuple[FlowMatrix, ...],
        test: HeldOutFlows,
        rows: RowIndices,
        names: tuple[ClassName, ...],
    ) -> GuardedHoldout:
        guarded = original(training, test, rows, names)
        exclusions = ExclusionCounts(
            training_overlap=FlowCount(guarded.exclusions.training_overlap + 1),
            repeated_input_class=guarded.exclusions.repeated_input_class,
        )
        return GuardedHoldout(
            test=HeldOutFlows(guarded.test.flows[1:], guarded.test.classes[1:]),
            rows=guarded.rows[1:],
            exclusions=exclusions,
        )

    monkeypatch.setattr(sites, "guard_scaled_test", remove_one)
    filtered = draw_sites(LAYOUT)
    assert filtered.sample.data == baseline.sample.data
    assert filtered.sample.partition != baseline.sample.partition
    assert (
        filtered.test_exclusions.training_overlap == baseline.test_exclusions.training_overlap + 1
    )
    np.testing.assert_array_equal(filtered.test_rows, baseline.test_rows[1:])
    np.testing.assert_array_equal(filtered.test.classes, baseline.test.classes[1:])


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


@pytest.mark.parametrize("layout", [EDGE_LAYOUT, DEVICE_LAYOUT])
def test_roles_stay_apart_in_every_kind_of_dataset(layout: SiteLayout) -> None:
    write_edge(60, copies=2)
    write_devices(80)
    draw = draw_sites(layout)
    recipient = draw.federation.recipient
    labeled, unlabeled, test = map(_rows, (recipient.labeled, recipient.unlabeled, draw.test.flows))
    assert np.bincount(recipient.classes).tolist() == [5] * len(draw.federation.classes)
    assert not labeled & unlabeled
    assert not test & (labeled | unlabeled)
    for peer in draw.federation.peers:
        assert len(peer.flows)
        assert not test & _rows(peer.flows)


def test_a_flow_with_two_classes_is_not_both_labeled_and_unlabeled() -> None:
    write_devices(40)
    for name in ("gafgyt_tcp", "gafgyt_udp"):
        write_capture(OriginName(DEVICES[0]), ClassName(name), range(40))
    draw = draw_sites(DEVICE_LAYOUT)
    recipient = draw.federation.recipient
    assert _rows(recipient.labeled)
    assert not _rows(recipient.labeled) & _rows(recipient.unlabeled)


def test_the_recipient_device_follows_the_place_of_the_seed() -> None:
    layouts = [DEVICE_LAYOUT.model_copy(update={"seed": Seed(seed)}) for seed in (0, 1, 2)]
    assert tuple(map(choose_recipient, layouts)) == DEVICES
    unknown = DEVICE_LAYOUT.model_copy(update={"seed": Seed(9)})
    with pytest.raises(ConfigurationError, match="Seed 9"):
        choose_recipient(unknown)


def test_confirmation_seeds_choose_a_device_only_in_their_own_group() -> None:
    layout = DEVICE_LAYOUT.model_copy(update={"seed": Seed(202)})
    with pytest.raises(ConfigurationError, match="Seed 202"):
        choose_recipient(layout)
    change_study("experiments", "seed_group", value="confirmation")
    assert choose_recipient(layout) == DEVICES[1]


def test_devices_without_mirai_join_only_when_asked_for() -> None:
    views = peer_device_views(DEVICE_LAYOUT)
    assert list(views)[:2] == list(DEVICES[1:])
    assert list(views.values()) == [
        "family", "behaviour", "transport", "mirai_specialist", "family", "behaviour",
    ]  # fmt: skip
    write_devices(40)
    assert list(peer_device_views(EVERY_DEVICE).items())[6:] == [
        ("Ennio_Doorbell", "family"),
        ("Samsung_SNH_1011_N_Webcam", "behaviour"),
    ]
    hidden = draw_sites(EVERY_DEVICE).hidden
    assert [len(np.unique(classes)) for classes in hidden.peer_classes] == [11] * 6 + [6] * 2
    oversized = EVERY_DEVICE.model_copy(update={"peers": SiteCount(9)})
    with pytest.raises(ConfigurationError, match="only 8 peer devices"):
        _ = peer_device_views(oversized)


def test_the_condition_without_mirai_adds_the_devices_that_never_saw_it() -> None:
    write_devices()
    layout = site_layout(
        Dataset.NBAIOT, ConditionName("devices_without_mirai"), LabelCount(5), Seed(0)
    )
    usual, more = draw_sites(DEVICE_LAYOUT), draw_sites(layout)
    lacking = [sorted(np.setdiff1d(range(11), found)) for found in more.hidden.peer_classes]
    mirai = [
        index for index, name in enumerate(more.federation.classes) if name.startswith("mirai")
    ]
    assert lacking == [[]] * 6 + [mirai] * 2
    assert len(usual.federation.peers) == 6
    np.testing.assert_array_equal(usual.test.classes, more.test.classes)


def test_test_flows_seen_in_the_training_of_any_device_are_dropped() -> None:
    write_devices(40)
    own, peer = OriginName(DEVICES[0]), OriginName(DEVICES[1])
    write_capture(own, ClassName("benign"), range(100, 140))
    write_capture(peer, ClassName("mirai_udp"), range(135, 175))
    assert np.bincount(draw_sites(DEVICE_LAYOUT).test.classes).tolist() == [5, *[10] * 10]
    write_capture(peer, ClassName("mirai_udp"), range(130, 170))
    with pytest.raises(DataIntegrityError, match="too few test flows of class benign"):
        draw_sites(DEVICE_LAYOUT)


def test_the_test_period_of_a_device_changes_nothing_in_training() -> None:
    write_devices(40)
    first = draw_sites(DEVICE_LAYOUT)
    changed = [*range(1000, 1030), *range(10**6, 10**6 + 10)]
    write_capture(OriginName(DEVICES[0]), ClassName("benign"), changed)
    second = draw_sites(DEVICE_LAYOUT)
    assert not np.array_equal(first.test.flows, second.test.flows)
    np.testing.assert_array_equal(
        first.federation.recipient.labeled, second.federation.recipient.labeled
    )
    for one, other in zip(first.federation.peers, second.federation.peers, strict=True):
        np.testing.assert_array_equal(one.flows, other.flows)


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


def _under(condition: str) -> SiteLayout:
    return LAYOUT.model_copy(update={"condition": ConditionName(condition)})


@pytest.mark.parametrize("condition", ["strongly_skewed_mix", "mostly_benign", "full_rank"])
def test_the_roles_stay_separate_in_every_condition(condition: str) -> None:
    write_hosts(400, copies=2)
    change_study("datasets", "ton_iot", "most_flows_per_class", value=100)
    change_study("sites", "fewest_attack_flows", value=1)
    layout = site_layout(Dataset.TON_IOT, ConditionName(condition), LabelCount(5), Seed(0))
    draw = draw_sites(layout)
    recipient = draw.federation.recipient
    test, labeled = _rows(draw.test.flows), _rows(recipient.labeled)
    unlabeled = _rows(recipient.unlabeled)
    peers = [_rows(peer.flows) for peer in draw.federation.peers]
    assert len(peers) == layout.peers
    assert not test & (labeled | unlabeled)
    assert not labeled & unlabeled
    assert len(test) == len(draw.test.flows)
    assert len(unlabeled) == len(recipient.unlabeled)
    for flows in peers:
        assert not flows & (test | labeled | unlabeled)


def test_a_smaller_concentration_gives_more_skewed_peers() -> None:
    write_hosts(200)

    def largest_share(condition: str) -> float:
        draw = draw_sites(_under(condition))
        counts = [np.bincount(classes, minlength=10) for classes in draw.hidden.peer_classes]
        table = np.stack(counts)
        return np.mean(table.max(axis=0) / table.sum(axis=0)).item()

    shares = [largest_share(name) for name in ("standard", "skewed_mix", "strongly_skewed_mix")]
    assert shares[0] < 0.4 < shares[1] < shares[2]


def test_skewed_peers_change_neither_the_recipient_nor_the_test_flows() -> None:
    write_hosts(100)
    even, skewed = draw_sites(LAYOUT), draw_sites(_under("skewed_mix"))
    np.testing.assert_array_equal(even.test.classes, skewed.test.classes)
    np.testing.assert_array_equal(even.hidden.unlabeled_classes, skewed.hidden.unlabeled_classes)


def test_every_skewed_peer_keeps_two_groups_and_its_empty_groups_keep_their_place() -> None:
    write_hosts(100)
    change_study("conditions", "concentrations", "skewed_mix", value=0.02)
    change_study("sites", "fewest_peer_flows", value=5)
    change_study("sites", "most_draws", value=1000)
    peers = draw_sites(_under("skewed_mix")).federation.peers
    assert all(len(np.unique(peer.groups)) >= 2 for peer in peers)
    assert any(len(np.unique(peer.groups)) < peer.group_count for peer in peers)
    assert [peer.group_count for peer in peers] == [6, 5, 3, 3]


def test_a_draw_without_enough_groups_is_refused() -> None:
    write_hosts(60)
    change_study("sites", "fewest_groups", value=7)
    for condition in ("standard", "skewed_mix"):
        layout = _under(condition)
        with pytest.raises(DataIntegrityError, match="of 7 groups"):
            draw_sites(layout)


def test_attacks_are_removed_until_benign_flows_reach_their_share() -> None:
    write_hosts(400)
    change_study("datasets", "ton_iot", "most_flows_per_class", value=100)
    change_study("sites", "fewest_attack_flows", value=1)
    draw = draw_sites(_under("mostly_benign"))
    benign = draw.federation.benign
    for classes in (draw.test.classes, draw.hidden.unlabeled_classes):
        assert np.mean(np.equal(classes, benign)).item() == pytest.approx(0.9, abs=0.01)
    assert np.all(np.bincount(draw.test.classes) > 0)
    assert np.sum(np.equal(draw.test.classes, benign)) == 170
    assert np.bincount(draw.federation.recipient.classes).tolist() == [5] * 10


def test_recorded_benign_flows_stay_on_their_side_when_attacks_are_removed() -> None:
    write_recordings()
    change_study("sites", "fewest_attack_flows", value=0)
    layout = RECORDED.model_copy(update={"condition": ConditionName("mostly_benign")})
    usual, mostly_benign = draw_sites(RECORDED), draw_sites(layout)
    benign = mostly_benign.federation.benign
    first, second = (np.bincount(draw.test.classes).tolist() for draw in (usual, mostly_benign))
    assert 0 < second[benign] <= first[benign]
    assert np.mean(np.equal(mostly_benign.test.classes, benign)) > 0.85


def test_a_benign_share_is_reached_without_repeating_a_flow() -> None:
    change_study("sites", "fewest_attack_flows", value=2)
    classes = np.repeat(np.arange(3), [90, 40, 3])
    goal = Prevalence(ClassIndex(0), Share(0.9), FlowCount(133))
    rows = np.arange(len(classes))
    found = reach_benign_share(rows, classes, goal, np.random.default_rng(0))
    assert len(np.unique(found)) == len(found) == 100
    assert np.bincount(classes[found]).tolist()[0] == 90
    assert np.bincount(classes[found]).tolist()[2] >= 2
    few_attacks = np.concatenate([rows[:90], rows[90:94]])
    found = reach_benign_share(few_attacks, classes, goal, np.random.default_rng(0))
    assert np.bincount(classes[found]).tolist() == [36, 4]
    with pytest.raises(DataIntegrityError, match="20 benign flows allow 2 attacks, but 4"):
        reach_benign_share(rows[70:], classes, goal, np.random.default_rng(0))


def test_the_limit_on_unlabeled_flows_does_not_remove_rare_attacks() -> None:
    write_hosts(400)
    change_study("datasets", "ton_iot", "most_flows_per_class", value=100)
    change_study("sites", "fewest_attack_flows", value=1)
    change_study("sites", "most_unlabeled_flows", value=100)
    draw = draw_sites(_under("mostly_benign"))
    counts = np.bincount(draw.hidden.unlabeled_classes, minlength=10)
    assert counts.sum() == 100
    assert counts[draw.federation.benign] == 90
    assert counts.min() >= 1


def test_partition_identity_is_repeatable_and_distinguishes_draws() -> None:
    write_hosts(100)
    first = draw_sites(LAYOUT).sample
    assert first == draw_sites(LAYOUT).sample
    other = draw_sites(LAYOUT.model_copy(update={"seed": Seed(LAYOUT.seed + 1)})).sample
    assert first.data == other.data
    assert first.partition != other.partition


@pytest.mark.parametrize("layout", [LAYOUT, RECORDED])
def test_test_row_indices_match_the_held_out_classes(layout: SiteLayout) -> None:
    _write_repeated_flows(layout)
    table = prepare_dataset(layout.dataset)
    identity = identify_flows(table)
    roles = assign_roles(table, identity, layout)
    expected = without_repeats(roles.test, identity, table.classes)
    draw = draw_sites(layout)
    np.testing.assert_array_equal(draw.test_rows, expected)
    np.testing.assert_array_equal(draw.test.classes, table.classes[draw.test_rows])
    assert len(np.unique(draw.test_rows)) == len(draw.test_rows)
