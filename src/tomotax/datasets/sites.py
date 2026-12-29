import hashlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import cycle, islice

import numpy as np

from tomotax.config import (
    DatasetSettings,
    DeviceDatasetSettings,
    dataset_settings,
    recording_settings,
    study_config,
)
from tomotax.datasets.adapters.nbaiot import period_origin
from tomotax.datasets.flows import (
    CategoryCoverage,
    FlowTable,
    category_coverage,
    combine_summaries,
    identify_rows,
    scaling_traffic,
    summarize_site,
)
from tomotax.datasets.prepare import current_inputs, prepare_dataset
from tomotax.datasets.taxonomies import (
    View,
    label_view,
    peer_views,
    share_views,
    site_condition,
    usual_peers,
)
from tomotax.runtime.compute import random_generator
from tomotax.runtime.logs import step
from tomotax.types import (
    CapturePeriod,
    ClassIndex,
    ClassName,
    ClassVector,
    Concentration,
    ConditionName,
    ConfigurationError,
    DataIntegrityError,
    Dataset,
    FailureDetail,
    FileDigest,
    FlowCount,
    FlowIdentity,
    FlowMatrix,
    FrozenRecord,
    GroupCount,
    GroupVector,
    Kibibytes,
    LabelCount,
    LabelMap,
    OriginName,
    OriginVector,
    RandomStream,
    RowIndices,
    SampleIdentity,
    Seed,
    Share,
    SiteCount,
    SiteName,
    TestExclusions,
    ViewName,
)


class SiteLayout(FrozenRecord):
    dataset: Dataset
    condition: ConditionName
    peers: SiteCount
    labels: LabelCount
    seed: Seed

    def has_usual_peers(self) -> bool:
        return self.peers == usual_peers(self.dataset)


@dataclass(frozen=True, slots=True)
class PeerSite:
    name: SiteName
    flows: FlowMatrix
    groups: GroupVector
    group_count: GroupCount


@dataclass(frozen=True, slots=True)
class RecipientSite:
    labeled: FlowMatrix
    classes: ClassVector
    unlabeled: FlowMatrix


@dataclass(frozen=True, slots=True)
class HeldOutFlows:
    flows: FlowMatrix
    classes: ClassVector


@dataclass(frozen=True, slots=True)
class HiddenLabels:
    label_maps: tuple[LabelMap, ...]
    peer_classes: tuple[ClassVector, ...]
    unlabeled_classes: ClassVector


@dataclass(frozen=True, slots=True)
class Federation:
    classes: tuple[ClassName, ...]
    benign: ClassIndex
    critical: tuple[ClassIndex, ...]
    recipient: RecipientSite
    peers: tuple[PeerSite, ...]


@dataclass(frozen=True, slots=True)
class SiteDraw:
    sample: SampleIdentity
    federation: Federation
    test: HeldOutFlows
    hidden: HiddenLabels
    scaling: Kibibytes
    coverage: CategoryCoverage
    test_rows: RowIndices
    test_exclusions: TestExclusions


@dataclass(frozen=True, slots=True)
class Roles:
    peers: RowIndices
    recipient: RowIndices
    test: RowIndices


@dataclass(frozen=True, slots=True)
class Prevalence:
    benign: ClassIndex
    share: Share
    most_flows: FlowCount


@dataclass(frozen=True, slots=True)
class RecipientRows:
    labeled: RowIndices
    unlabeled: RowIndices


@dataclass(frozen=True, slots=True)
class PeerRows:
    name: SiteName
    view: View
    rows: RowIndices


@dataclass(frozen=True, slots=True)
class SiteRows:
    recipient: RecipientRows
    peers: tuple[PeerRows, ...]
    test: RowIndices


@dataclass(frozen=True, slots=True)
class PeerPool:
    rows: RowIndices
    classes: ClassVector
    identity: FlowIdentity
    groups: tuple[GroupVector, ...]


def site_layout(
    dataset: Dataset, condition: ConditionName, labels: LabelCount, seed: Seed
) -> SiteLayout:
    peers = site_condition(dataset, condition).peers
    return SiteLayout(dataset=dataset, condition=condition, peers=peers, labels=labels, seed=seed)


def identify_flows(table: FlowTable) -> FlowIdentity:
    columns = [table.measures.astype(np.float64) + 0, table.categories.astype(np.float64)]
    return identify_rows(np.concatenate(columns, axis=1))


def without_repeats(rows: RowIndices, identity: FlowIdentity, labels: GroupVector) -> RowIndices:
    pairs = np.stack([identity[rows], labels[rows]], axis=1)
    return rows[np.sort(np.unique(pairs, axis=0, return_index=True)[1])]


def _share_out_unused(
    owners: GroupVector, flows: RowIndices, generator: np.random.Generator
) -> None:
    unused = generator.permutation(flows[owners[flows] < 0])
    for role, part in enumerate(np.array_split(unused, 2), start=1):
        owners[part] = role


def _split_class(flows: RowIndices, dataset: Dataset) -> list[RowIndices]:
    settings = dataset_settings(dataset, DatasetSettings)
    kept = flows[: settings.most_flows_per_class]
    shares = np.array([settings.peer_share, settings.peer_share + settings.recipient_share])
    return np.split(kept, np.rint(shares * len(kept)).astype(np.int64))


def _own_parts(owners: GroupVector, parts: Sequence[RowIndices], place: FailureDetail) -> None:
    if not all(map(len, parts)):
        raise DataIntegrityError(f"There are too few flows of class {place}")
    for role, part in enumerate(parts):
        owners[part] = role


def _rows_by_role(owned: GroupVector) -> Roles:
    peers, recipient, test = (np.flatnonzero(np.equal(owned, role)) for role in range(1 + 2))
    return Roles(peers, recipient, test)


@step
def assign_flows(table: FlowTable, identity: FlowIdentity, layout: SiteLayout) -> Roles:
    generator = random_generator(layout.seed, RandomStream.ROLES)
    first_rows = np.unique(identity, return_index=True)[1]
    classes = table.classes[first_rows]
    owners = np.full(len(first_rows), -1)
    for index, name in enumerate(table.names.classes):
        flows = generator.permutation(np.flatnonzero(np.equal(classes, index)))
        parts = _split_class(flows, layout.dataset)
        _own_parts(owners, parts, FailureDetail(f"{name} in {layout.dataset}"))
    if site_condition(layout.dataset, layout.condition).benign_share is not None:
        benign = table.names.classes.index(study_config().datasets[layout.dataset].benign)
        _share_out_unused(owners, np.flatnonzero(np.equal(classes, benign)), generator)
    return _rows_by_role(owners[identity])


def choose_test_recordings(table: FlowTable, layout: SiteLayout) -> OriginVector:
    generator = random_generator(layout.seed, RandomStream.TEST_RECORDINGS)
    share = recording_settings(layout.dataset).test_share
    chosen: list[OriginVector] = []
    for index, name in enumerate(table.names.classes):
        found = generator.permutation(np.unique(table.origins[table.classes == index]))
        if len(found) <= 1:
            raise DataIntegrityError(
                f"{layout.dataset} needs two recordings of class {name} and has {len(found)}"
            )
        count = min(max(1, round(share * len(found))), len(found) - 1)
        chosen.append(found[:count])
    return np.sort(np.concatenate(chosen))


@step
def assign_recordings(table: FlowTable, identity: FlowIdentity, layout: SiteLayout) -> Roles:
    generator = random_generator(layout.seed, RandomStream.ROLES)
    shuffled = generator.permutation(len(identity))
    kept_rows = shuffled[np.unique(identity[shuffled], return_index=True)[1]]
    classes = table.classes[kept_rows]
    tested = np.isin(table.origins, choose_test_recordings(table, layout))
    most_tested = recording_settings(layout.dataset).most_test_flows_per_class
    owners = np.full(len(kept_rows), -1)
    for index, name in enumerate(table.names.classes):
        flows = generator.permutation(np.flatnonzero(np.equal(classes, index)))
        held_out = tested[kept_rows[flows]]
        peers, recipient, _ = _split_class(flows[~held_out], layout.dataset)
        parts = (peers, recipient, flows[held_out][:most_tested])
        _own_parts(owners, parts, FailureDetail(f"{name} in {layout.dataset}"))
    owned = owners[identity]
    owned[np.not_equal(np.equal(owned, 2), tested)] = -1
    return _rows_by_role(owned)


def assign_roles(table: FlowTable, identity: FlowIdentity, layout: SiteLayout) -> Roles:
    if dataset_settings(layout.dataset, DatasetSettings).recordings is None:
        return assign_flows(table, identity, layout)
    return assign_recordings(table, identity, layout)


def reach_benign_share(
    rows: RowIndices, classes: ClassVector, goal: Prevalence, generator: np.random.Generator
) -> RowIndices:
    shuffled = generator.permutation(rows)
    kinds = classes[shuffled]
    benign, attacks = shuffled[kinds == goal.benign], shuffled[kinds != goal.benign]
    benign = benign[: round(goal.most_flows * goal.share)]
    kinds = classes[attacks]
    most = round(len(benign) * (1 - goal.share) / goal.share)
    order = np.argsort(kinds, kind="stable")
    earlier = np.arange(len(order)) - np.searchsorted(kinds[order], kinds[order])
    needed = order[earlier < study_config().sites.fewest_attack_flows]
    if len(needed) > most:
        raise DataIntegrityError(
            f"{len(benign)} benign flows allow {most} attacks, but {len(needed)} are needed"
        )
    others = np.setdiff1d(np.arange(len(attacks)), needed)
    chosen = attacks[np.concatenate([needed, others])[:most]]
    allowed = round(len(chosen) * goal.share / (1 - goal.share))
    return generator.permutation(np.concatenate([benign[:allowed], chosen]))


def _set_prevalence(
    table: FlowTable, rows: RowIndices, layout: SiteLayout, stream: RandomStream
) -> RowIndices:
    share = site_condition(layout.dataset, layout.condition).benign_share
    if share is None:
        return rows
    benign = table.names.classes.index(study_config().datasets[layout.dataset].benign)
    most = len(rows)
    if stream is RandomStream.UNLABELED_PREVALENCE:
        most = min(most, study_config().sites.most_unlabeled_flows)
    goal = Prevalence(ClassIndex(benign), share, FlowCount(most))
    return reach_benign_share(rows, table.classes, goal, random_generator(layout.seed, stream))


def choose_labeled(table: FlowTable, rows: RowIndices, layout: SiteLayout) -> RecipientRows:
    generator = random_generator(layout.seed, RandomStream.RECIPIENT_LABELS)
    shuffled = generator.permutation(rows)
    labeled: list[RowIndices] = []
    for index, name in enumerate(table.names.classes):
        found = shuffled[table.classes[shuffled] == index]
        if len(found) <= layout.labels:
            raise DataIntegrityError(f"The recipient has too few flows of class {name}")
        labeled.append(found[: layout.labels])
    chosen = np.sort(np.concatenate(labeled))
    remaining = _set_prevalence(
        table,
        shuffled[~np.isin(shuffled, chosen)],
        layout,
        RandomStream.UNLABELED_PREVALENCE,
    )
    return RecipientRows(chosen, np.sort(remaining[: study_config().sites.most_unlabeled_flows]))


def deal_to_peers(rows: RowIndices, count: SiteCount, layout: SiteLayout) -> tuple[RowIndices, ...]:
    generator = random_generator(layout.seed, RandomStream.PEER_FLOWS)
    return tuple(np.array_split(generator.permutation(rows), count))


def deal_unevenly(
    pool: PeerPool, layout: SiteLayout, concentration: Concentration
) -> Iterator[tuple[RowIndices, ...]]:
    generator = random_generator(layout.seed, RandomStream.CLASS_MIX)
    distinct = without_repeats(pool.rows, pool.identity, pool.classes)
    ordered = distinct[np.argsort(pool.classes[distinct], kind="stable")]
    starts = np.unique(pool.classes[ordered], return_index=True)[1][1:]
    for _ in range(study_config().sites.most_draws):
        parts: list[list[RowIndices]] = []
        for members in np.split(ordered, starts):
            shares = generator.dirichlet(np.full(layout.peers, concentration))
            ends = np.rint(np.cumsum(shares)[:-1] * len(members)).astype(np.int64)
            parts.append(np.split(generator.permutation(members), ends))
        yield tuple(
            generator.permutation(np.concatenate(pieces)) for pieces in zip(*parts, strict=True)
        )


def _deals(pool: PeerPool, layout: SiteLayout) -> Iterator[tuple[RowIndices, ...]]:
    concentration = site_condition(layout.dataset, layout.condition).concentration
    if concentration is None:
        yield deal_to_peers(pool.rows, layout.peers, layout)
    else:
        yield from deal_unevenly(pool, layout, concentration)


def _limit_peer(rows: RowIndices, identity: FlowIdentity, groups: GroupVector) -> RowIndices:
    kept = without_repeats(rows, identity, groups)
    return np.sort(kept[: study_config().sites.largest_peer])


def _groups(table: FlowTable, view: View) -> GroupVector:
    return view.label_map.argmax(axis=1)[table.classes]


def choose_peer_rows(pool: PeerPool, layout: SiteLayout) -> tuple[RowIndices, ...]:
    limits = study_config().sites
    for dealt in _deals(pool, layout):
        chosen = tuple(
            _limit_peer(rows, pool.identity, groups)
            for rows, groups in zip(dealt, pool.groups, strict=True)
        )
        if all(
            len(rows) >= limits.fewest_peer_flows
            and len(np.unique(groups[rows])) >= limits.fewest_groups
            for rows, groups in zip(chosen, pool.groups, strict=True)
        ):
            return chosen
    raise DataIntegrityError(
        f"No draw gives every peer of {layout.dataset} {limits.fewest_peer_flows} flows "
        + f"of {limits.fewest_groups} groups"
    )


def _without_flows_of(rows: RowIndices, others: RowIndices, identity: FlowIdentity) -> RowIndices:
    return rows[~np.isin(identity[rows], identity[others])]


def _label_recipient(
    table: FlowTable, identity: FlowIdentity, rows: RowIndices, layout: SiteLayout
) -> RecipientRows:
    chosen = choose_labeled(table, without_repeats(rows, identity, table.classes), layout)
    unlabeled = _without_flows_of(chosen.unlabeled, chosen.labeled, identity)
    return RecipientRows(chosen.labeled, unlabeled)


def _draw_shared_flows(table: FlowTable, layout: SiteLayout) -> SiteRows:
    identity = identify_flows(table)
    roles = assign_roles(table, identity, layout)
    recipient = _label_recipient(table, identity, roles.recipient, layout)
    names = site_condition(layout.dataset, layout.condition).views
    views = share_views(peer_views(layout.dataset, names, table.names.classes), layout.peers)
    groups = tuple(_groups(table, view) for view in views)
    chosen = choose_peer_rows(PeerPool(roles.peers, table.classes, identity, groups), layout)
    test = without_repeats(roles.test, identity, table.classes)
    return SiteRows(
        recipient=recipient,
        peers=tuple(
            PeerRows(SiteName(view.name), view, rows)
            for view, rows in zip(views, chosen, strict=True)
        ),
        test=_set_prevalence(table, test, layout, RandomStream.TEST_PREVALENCE),
    )


def choose_recipient(layout: SiteLayout) -> OriginName:
    recipients = dataset_settings(layout.dataset, DeviceDatasetSettings).recipients
    seeds = study_config().experiments.chosen_seeds()
    if layout.seed not in seeds:
        raise ConfigurationError(f"Seed {layout.seed} is not in the chosen group of seeds")
    return recipients[seeds.index(layout.seed) % len(recipients)]


def peer_device_views(layout: SiteLayout) -> Mapping[OriginName, ViewName]:
    settings = dataset_settings(layout.dataset, DeviceDatasetSettings)
    recipient = choose_recipient(layout)
    names = site_condition(layout.dataset, layout.condition).views
    complete = [device for device in settings.recipients if device != recipient]
    views = {
        **dict(zip(complete, cycle(names), strict=False)),
        **settings.partial_devices,
    }
    if layout.peers > len(views):
        raise ConfigurationError(f"{layout.dataset} has only {len(views)} peer devices")
    return dict(islice(views.items(), layout.peers))


def _period_rows(table: FlowTable, device: OriginName, period: CapturePeriod) -> RowIndices:
    origin = table.names.origins.index(period_origin(device, period))
    return np.flatnonzero(np.equal(table.origins, origin))


def _draw_devices(table: FlowTable, layout: SiteLayout) -> SiteRows:
    identity = identify_flows(table)
    device = choose_recipient(layout)
    own = _period_rows(table, device, CapturePeriod.TRAINING)
    training = [own]
    peers: list[PeerRows] = []
    for peer, name in peer_device_views(layout).items():
        rows = _period_rows(table, peer, CapturePeriod.TRAINING)
        view = label_view(layout.dataset, name, table.names.classes)
        (dealt,) = deal_to_peers(rows, SiteCount(1), layout)
        training.append(rows)
        peers.append(
            PeerRows(SiteName(peer), view, _limit_peer(dealt, identity, _groups(table, view)))
        )
    held_out = _period_rows(table, device, CapturePeriod.TEST)
    unseen = _without_flows_of(held_out, np.concatenate(training), identity)
    test = without_repeats(unseen, identity, table.classes)
    for index, name in enumerate(table.names.classes):
        if index not in table.classes[test]:
            raise DataIntegrityError(f"{device} has too few test flows of class {name}")
    return SiteRows(_label_recipient(table, identity, own, layout), tuple(peers), test)


def _choose_rows(table: FlowTable, layout: SiteLayout) -> SiteRows:
    match study_config().datasets[layout.dataset]:
        case DatasetSettings():
            return _draw_shared_flows(table, layout)
        case DeviceDatasetSettings():
            return _draw_devices(table, layout)


def _class_positions(
    classes: tuple[ClassName, ...], names: Sequence[ClassName]
) -> tuple[ClassIndex, ...]:
    return tuple(ClassIndex(classes.index(name)) for name in names)


def partition_digest(rows: SiteRows) -> FileDigest:
    digest = hashlib.sha256()
    parts = (
        rows.recipient.labeled,
        rows.recipient.unlabeled,
        *(peer.rows for peer in rows.peers),
        rows.test,
    )
    for part in parts:
        digest.update(np.asarray([len(part)], dtype="<u8").tobytes())
        digest.update(np.asarray(part, dtype="<i8").tobytes())
    return FileDigest(digest.hexdigest())


@dataclass(frozen=True, slots=True)
class GuardedHoldout:
    test: HeldOutFlows
    rows: RowIndices
    exclusions: TestExclusions


@step
def guard_scaled_test(
    training: Sequence[FlowMatrix],
    test: HeldOutFlows,
    rows: RowIndices,
    names: tuple[ClassName, ...],
) -> GuardedHoldout:
    if len(test.flows) != len(test.classes) or len(rows) != len(test.classes):
        raise DataIntegrityError("Scaled test inputs, labels and row identities must align")
    joined = np.concatenate([*training, test.flows])
    if joined.dtype != np.dtype(np.float32) or not np.isfinite(joined).all():
        raise DataIntegrityError("Scaled model inputs must be finite float32 values")
    joined += np.float32(0)
    identity = identify_rows(joined)
    boundary = sum(map(len, training))
    test_identity = identity[boundary:]
    overlap = np.isin(test_identity, identity[:boundary])
    eligible = np.flatnonzero(~overlap)
    pairs = np.stack([test_identity[eligible], test.classes[eligible]], axis=1)
    _, first = np.unique(pairs, axis=0, return_index=True)
    kept = eligible[np.sort(first)]
    classes = test.classes[kept]
    missing = [
        name for index, name in enumerate(names) if index in test.classes and index not in classes
    ]
    if missing:
        raise DataIntegrityError(f"Post-scaling test isolation removed every flow of {missing}")
    return GuardedHoldout(
        test=HeldOutFlows(test.flows[kept], classes),
        rows=rows[kept],
        exclusions=TestExclusions(
            training_overlap=FlowCount(np.count_nonzero(overlap).item()),
            repeated_input_class=FlowCount(len(eligible) - len(kept)),
        ),
    )


@step
def draw_sites(layout: SiteLayout) -> SiteDraw:
    data = current_inputs(layout.dataset)
    table = prepare_dataset(layout.dataset)
    if current_inputs(layout.dataset) != data:
        raise DataIntegrityError(f"Inputs changed during site draw for {layout.dataset}")
    settings = study_config().datasets[layout.dataset]
    rows = _choose_rows(table, layout)
    recipient, test = rows.recipient, rows.test
    training = (
        np.concatenate([recipient.labeled, recipient.unlabeled]),
        *(peer.rows for peer in rows.peers),
    )
    summaries = [summarize_site(table, site) for site in training]
    scaler = combine_summaries(summaries)
    benign, *critical = _class_positions(table.names.classes, (settings.benign, *settings.critical))
    own = RecipientSite(
        labeled=scaler.apply(table, recipient.labeled),
        classes=table.classes[recipient.labeled],
        unlabeled=scaler.apply(table, recipient.unlabeled),
    )
    peers = tuple(
        PeerSite(
            name=peer.name,
            flows=scaler.apply(table, peer.rows),
            groups=_groups(table, peer.view)[peer.rows],
            group_count=GroupCount(len(peer.view.groups)),
        )
        for peer in rows.peers
    )
    guarded = guard_scaled_test(
        (own.labeled, own.unlabeled, *(peer.flows for peer in peers)),
        HeldOutFlows(scaler.apply(table, test), table.classes[test]),
        test,
        table.names.classes,
    )
    rows = replace(rows, test=guarded.rows)
    return SiteDraw(
        coverage=category_coverage(summaries[0], scaler),
        scaling=scaling_traffic(summaries[1:], scaler),
        sample=SampleIdentity(data=data, partition=partition_digest(rows)),
        federation=Federation(
            classes=table.names.classes,
            benign=benign,
            critical=tuple(critical),
            recipient=own,
            peers=peers,
        ),
        test=guarded.test,
        test_rows=guarded.rows,
        test_exclusions=guarded.exclusions,
        hidden=HiddenLabels(
            label_maps=tuple(peer.view.label_map for peer in rows.peers),
            peer_classes=tuple(table.classes[peer.rows] for peer in rows.peers),
            unlabeled_classes=table.classes[recipient.unlabeled],
        ),
    )
