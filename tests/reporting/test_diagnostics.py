import csv
import json

from tests.support.layouts import standard_layout
from tomotax.core.code_statistics import CodeStatistics
from tomotax.datasets.scaling import CategoryCoverage
from tomotax.experiment.diagnostics import ClassInformation, InformationReport, SiteReport
from tomotax.paths import information_table_path, sites_table_path
from tomotax.reporting.diagnostics import (
    information_table,
    sites_table,
    write_information_table,
    write_sites_table,
)
from tomotax.reporting.tables import csv_text
from tomotax.types import (
    ClassCount,
    ClassName,
    CodeDistance,
    Information,
    ItemCount,
    MapRank,
    Share,
    SiteCount,
    Study,
)

INFORMATION = InformationReport(
    layout=standard_layout(seed=2),
    classes=tuple(
        ClassInformation(
            name=ClassName(name),
            information=Information(0.25),
            prior_f1=Share(0.5),
            fused_f1=Share(0.75),
        )
        for name in ("ddos", "xss")
    ),
)
SITES = SiteReport(
    layout=standard_layout(),
    peers=SiteCount(4),
    coverage=CategoryCoverage(retained_locally=ItemCount(55), displaced=ItemCount(9)),
    classes=ClassCount(10),
    codes=CodeStatistics(
        rank=MapRank(9),
        smallest_distance=CodeDistance(0),
        collisions=((ClassName("injection"), ClassName("xss")),),
    ),
    recoverable_classes=ItemCount(8),
    unshifted_gap=Share(0.1),
    benign_share=Share(0.9),
)


def test_every_class_has_its_own_row_with_the_information_it_gained() -> None:
    rows = list(csv.DictReader(csv_text(information_table([INFORMATION])).splitlines()))
    assert [row["class"] for row in rows] == ["ddos", "xss"]
    assert rows[0]["information"] == "0.250000"
    assert (rows[0]["condition"], rows[0]["seed"]) == ("standard", "2")


def test_the_sites_table_shows_rank_distance_and_recovery() -> None:
    [row] = csv.DictReader(csv_text(sites_table([SITES])).splitlines())
    assert (row["map_rank"], row["smallest_code_distance"]) == ("9", "0")
    assert (row["locally_retained_category_cells"], row["displaced_category_cells"]) == ("55", "9")
    assert json.loads(row["identical_peer_codes"]) == [["injection", "xss"]]
    assert (row["recoverable_classes"], row["mixture_gap_without_label_shift"]) == ("8", "0.100000")


def test_both_tables_are_written() -> None:
    write_information_table(Study.COMPONENTS, [INFORMATION])
    write_sites_table(Study.TAXONOMIES, [SITES])
    assert information_table_path(Study.COMPONENTS).is_file()
    assert sites_table_path(Study.TAXONOMIES).is_file()
