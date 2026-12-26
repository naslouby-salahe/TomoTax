import json
from collections.abc import Sequence

from tomotax.datasets.sites import SiteLayout
from tomotax.experiment.diagnostics import InformationReport, SiteReport
from tomotax.paths import information_table_path, sites_table_path
from tomotax.reporting.tables import Table, csv_text
from tomotax.runtime.logs import step
from tomotax.runtime.storage import write_text
from tomotax.types import Study, TableColumn, TableText


def _header(*columns: TableColumn) -> tuple[TableText, ...]:
    place = (TableColumn.DATASET, TableColumn.LABELS, TableColumn.CONDITION, TableColumn.SEED)
    return tuple(map(TableText, (*place, *columns)))


def _place(layout: SiteLayout) -> list[TableText]:
    texts = (layout.dataset, f"{layout.labels}", layout.condition, f"{layout.seed}")
    return [TableText(text) for text in texts]


def information_table(reports: Sequence[InformationReport]) -> Table:
    return Table(
        _header(
            TableColumn.CLASS, TableColumn.INFORMATION, TableColumn.PRIOR_F1, TableColumn.FUSED_F1
        ),
        tuple(
            (
                *_place(report.layout),
                TableText(found.name),
                TableText(f"{found.information:.6f}"),
                TableText(f"{found.prior_f1:.6f}"),
                TableText(f"{found.fused_f1:.6f}"),
            )
            for report in reports
            for found in report.classes
        ),
    )


def sites_table(reports: Sequence[SiteReport]) -> Table:
    return Table(
        _header(
            TableColumn.PEERS,
            TableColumn.CLASSES,
            TableColumn.MAP_RANK,
            TableColumn.SMALLEST_DISTANCE,
            TableColumn.COLLISIONS,
            TableColumn.LOCAL_CELLS,
            TableColumn.DISPLACED_CELLS,
            TableColumn.RECOVERABLE_CLASSES,
            TableColumn.UNSHIFTED_GAP,
            TableColumn.BENIGN_SHARE,
        ),
        tuple(
            (
                *_place(report.layout),
                TableText(f"{report.peers}"),
                TableText(f"{report.classes}"),
                TableText(f"{report.codes.rank}"),
                TableText(f"{report.codes.smallest_distance}"),
                TableText(json.dumps(report.codes.collisions)),
                TableText(f"{report.coverage.retained_locally}"),
                TableText(f"{report.coverage.displaced}"),
                TableText(f"{report.recoverable_classes}"),
                TableText(f"{report.unshifted_gap:.6f}"),
                TableText(f"{report.benign_share:.4f}"),
            )
            for report in reports
        ),
    )


@step
def write_information_table(study: Study, reports: Sequence[InformationReport]) -> None:
    write_text(information_table_path(study), csv_text(information_table(reports)))


@step
def write_sites_table(study: Study, reports: Sequence[SiteReport]) -> None:
    write_text(sites_table_path(study), csv_text(sites_table(reports)))
