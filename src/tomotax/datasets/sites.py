from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import cycle, islice

import numpy as np

from tomotax.config import (
    DatasetSettings,
    DeviceDatasetSettings,
    dataset_settings,
    recording_settings,
    study_config,
)
from tomotax.datasets.flows import FlowTable, identify_rows
from tomotax.datasets.nbaiot import period_origin
from tomotax.datasets.prepare import prepare_dataset
from tomotax.datasets.scaling import combine_summaries, summarize_site
from tomotax.datasets.taxonomies import View, label_view, peer_views, share_views, usual_peers
from tomotax.runtime.logs import step
from tomotax.runtime.randomness import random_generator
from tomotax.types import (
    CapturePeriod,
    ClassIndex,
    ClassName,
    ClassVector,
    ConfigurationError,
    DataIntegrityError,
    Dataset,
    FailureDetail,
    FlowIdentity,
    FlowMatrix,
    FrozenRecord,
    GroupCount,
    GroupVector,
    LabelCount,
    LabelMap,
    OriginName,
    OriginVector,
    RandomStream,
    RowIndices,
    Seed,
    SiteCount,
    SiteName,
    ViewName,
)


class SiteLayout(FrozenRecord):
    dataset: Dataset
    labels: LabelCount
    seed: Seed
    peers: SiteCount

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
    federation: Federation
    test: HeldOutFlows
    hidden: HiddenLabels


@dataclass(frozen=True, slots=True)
class Roles:
    peers: RowIndices
    recipient: RowIndices
    test: RowIndices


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


def identify_flows(table: FlowTable) -> FlowIdentity:
    columns = [table.measures.astype(np.float64) + 0, table.categories.astype(np.float64)]
    return identify_rows(np.concatenate(columns, axis=1))


def without_repeats(rows: RowIndices, identity: FlowIdentity, labels: GroupVector) -> RowIndices:
    pairs = np.stack([identity[rows], labels[rows]], axis=1)
    return rows[np.sort(np.unique(pairs, axis=0, return_index=True)[1])]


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


def assign_flows(table: FlowTable, identity: FlowIdentity, layout: SiteLayout) -> Roles:
    generator = random_generator(layout.seed, RandomStream.ROLES)
    first_rows = np.unique(identity, return_index=True)[1]
    classes = table.classes[first_rows]
    owners = np.full(len(first_rows), -1)
    for index, name in enumerate(table.names.classes):
        flows = generator.permutation(np.flatnonzero(np.equal(classes, index)))
        parts = _split_class(flows, layout.dataset)
        _own_parts(owners, parts, FailureDetail(f"{name} in {layout.dataset}"))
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
    remaining = shuffled[~np.isin(shuffled, chosen)]
    return RecipientRows(chosen, np.sort(remaining[: study_config().sites.most_unlabeled_flows]))


def deal_to_peers(rows: RowIndices, count: SiteCount, layout: SiteLayout) -> tuple[RowIndices, ...]:
    generator = random_generator(layout.seed, RandomStream.PEER_FLOWS)
    return tuple(np.array_split(generator.permutation(rows), count))


def _limit_peer(
    table: FlowTable, identity: FlowIdentity, view: View, rows: RowIndices
) -> RowIndices:
    kept = without_repeats(rows, identity, _groups(table, view))
    return np.sort(kept[: study_config().sites.largest_peer])


def _groups(table: FlowTable, view: View) -> GroupVector:
    return view.label_map.argmax(axis=1)[table.classes]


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
    views = share_views(peer_views(layout.dataset, table.names.classes), layout.peers)
    dealt = deal_to_peers(roles.peers, layout.peers, layout)
    return SiteRows(
        recipient=_label_recipient(table, identity, roles.recipient, layout),
        peers=tuple(
            PeerRows(SiteName(view.name), view, _limit_peer(table, identity, view, rows))
            for view, rows in zip(views, dealt, strict=True)
        ),
        test=without_repeats(roles.test, identity, table.classes),
    )


def choose_recipient(layout: SiteLayout) -> OriginName:
    recipients = dataset_settings(layout.dataset, DeviceDatasetSettings).recipients
    seeds = study_config().experiments.development_seeds
    if layout.seed not in seeds:
        raise ConfigurationError(f"Seed {layout.seed} is in no list of seeds")
    return recipients[seeds.index(layout.seed) % len(recipients)]


def peer_device_views(layout: SiteLayout) -> Mapping[OriginName, ViewName]:
    settings = dataset_settings(layout.dataset, DeviceDatasetSettings)
    recipient = choose_recipient(layout)
    complete = [device for device in settings.recipients if device != recipient]
    views = {
        **dict(zip(complete, cycle(settings.peer_views), strict=False)),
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
        peers.append(PeerRows(SiteName(peer), view, _limit_peer(table, identity, view, dealt)))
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


@step
def draw_sites(layout: SiteLayout) -> SiteDraw:
    table = prepare_dataset(layout.dataset)
    settings = study_config().datasets[layout.dataset]
    rows = _choose_rows(table, layout)
    recipient, test = rows.recipient, rows.test
    training = (
        np.concatenate([recipient.labeled, recipient.unlabeled]),
        *(peer.rows for peer in rows.peers),
    )
    scaler = combine_summaries([summarize_site(table, site) for site in training])
    benign, *critical = _class_positions(table.names.classes, (settings.benign, *settings.critical))
    return SiteDraw(
        federation=Federation(
            classes=table.names.classes,
            benign=benign,
            critical=tuple(critical),
            recipient=RecipientSite(
                labeled=scaler.apply(table, recipient.labeled),
                classes=table.classes[recipient.labeled],
                unlabeled=scaler.apply(table, recipient.unlabeled),
            ),
            peers=tuple(
                PeerSite(
                    name=peer.name,
                    flows=scaler.apply(table, peer.rows),
                    groups=_groups(table, peer.view)[peer.rows],
                    group_count=GroupCount(len(peer.view.groups)),
                )
                for peer in rows.peers
            ),
        ),
        test=HeldOutFlows(scaler.apply(table, test), table.classes[test]),
        hidden=HiddenLabels(
            label_maps=tuple(peer.view.label_map for peer in rows.peers),
            peer_classes=tuple(table.classes[peer.rows] for peer in rows.peers),
            unlabeled_classes=table.classes[recipient.unlabeled],
        ),
    )
