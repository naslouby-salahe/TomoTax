from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tomotax.config import recording_settings, study_config
from tomotax.datasets.flows import FlowTable
from tomotax.datasets.prepare import prepare_dataset
from tomotax.datasets.scaling import combine_summaries, summarize_site
from tomotax.datasets.taxonomies import peer_views, share_views, usual_peers
from tomotax.runtime.logs import step
from tomotax.runtime.randomness import random_generator
from tomotax.types import (
    ClassIndex,
    ClassName,
    ClassVector,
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
    OriginVector,
    RandomStream,
    RowIndices,
    Seed,
    SiteCount,
    SiteName,
    StoredArray,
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


def identify_flows(table: FlowTable) -> FlowIdentity:
    columns = [table.measures.astype(np.float64) + 0, table.categories.astype(np.float64)]
    cells = np.ascontiguousarray(np.concatenate(columns, axis=1))
    keys: StoredArray = cells.view(np.dtype(f"V{cells.strides[0]}")).ravel()
    return np.unique(keys, return_inverse=True)[1].astype(np.int64)


def without_repeats(rows: RowIndices, identity: FlowIdentity, labels: GroupVector) -> RowIndices:
    pairs = np.stack([identity[rows], labels[rows]], axis=1)
    return rows[np.sort(np.unique(pairs, axis=0, return_index=True)[1])]


def _split_class(flows: RowIndices, dataset: Dataset) -> list[RowIndices]:
    settings = study_config().datasets[dataset]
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
    if study_config().datasets[layout.dataset].recordings is None:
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


def _limit_peer(rows: RowIndices) -> RowIndices:
    return np.sort(rows[: study_config().sites.largest_peer])


def _class_positions(
    classes: tuple[ClassName, ...], names: Sequence[ClassName]
) -> tuple[ClassIndex, ...]:
    return tuple(ClassIndex(classes.index(name)) for name in names)


@step
def draw_sites(layout: SiteLayout) -> SiteDraw:
    table = prepare_dataset(layout.dataset)
    settings = study_config().datasets[layout.dataset]
    identity = identify_flows(table)
    roles = assign_roles(table, identity, layout)
    recipient = choose_labeled(
        table, without_repeats(roles.recipient, identity, table.classes), layout
    )
    views = share_views(peer_views(layout.dataset, table.names.classes), layout.peers)
    group_columns = [view.label_map.argmax(axis=1)[table.classes] for view in views]
    dealt = deal_to_peers(roles.peers, layout.peers, layout)
    peer_rows = [
        _limit_peer(without_repeats(rows, identity, groups))
        for rows, groups in zip(dealt, group_columns, strict=True)
    ]
    training = (np.concatenate([recipient.labeled, recipient.unlabeled]), *peer_rows)
    scaler = combine_summaries([summarize_site(table, rows) for rows in training])
    test = without_repeats(roles.test, identity, table.classes)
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
                    name=SiteName(view.name),
                    flows=scaler.apply(table, rows),
                    groups=groups[rows],
                    group_count=GroupCount(len(view.groups)),
                )
                for view, rows, groups in zip(views, peer_rows, group_columns, strict=True)
            ),
        ),
        test=HeldOutFlows(scaler.apply(table, test), table.classes[test]),
        hidden=HiddenLabels(
            label_maps=tuple(view.label_map for view in views),
            peer_classes=tuple(table.classes[rows] for rows in peer_rows),
            unlabeled_classes=table.classes[recipient.unlabeled],
        ),
    )
