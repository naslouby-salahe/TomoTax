import math

import numpy as np
import pytest

from tests.support.federations import shorten_study
from tests.support.layouts import standard_layout
from tests.support.raw_data import write_hosts
from tests.support.workspace import change_study
from tomotax.datasets.sites import SiteLayout, draw_sites
from tomotax.experiment import diagnostics
from tomotax.experiment.diagnostics import (
    InformationReport,
    describe_sites,
    information_by_class,
    measure_information,
    shift_ratios,
)
from tomotax.experiment.units import WorkUnit
from tomotax.types import ConditionName, SiteCount

LAYOUT = standard_layout()


def _refuse(unit: WorkUnit) -> InformationReport:
    raise AssertionError(f"{unit} was computed again")


def _under(condition: str, peers: int = 4) -> SiteLayout:
    return LAYOUT.model_copy(
        update={"condition": ConditionName(condition), "peers": SiteCount(peers)}
    )


def test_information_is_averaged_over_the_flows_of_each_true_class() -> None:
    even, classes = np.full((4, 2), 0.5), np.array([0, 0, 1, 1])
    fused = np.array([[0.9, 0.1], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    gained = 0.9 * math.log(1.8) + 0.1 * math.log(0.2)
    np.testing.assert_allclose(information_by_class(even, fused, classes), [gained / 2, 0])


def test_the_report_names_every_class_and_is_stored(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(60)
    shorten_study()
    report = measure_information(LAYOUT)
    assert len({found.name for found in report.classes}) == 10
    assert max(found.information for found in report.classes) > 0
    assert max(found.fused_f1 for found in report.classes) > 0
    monkeypatch.setattr(diagnostics, "_compute_information", _refuse)
    assert measure_information(LAYOUT) == report


def test_even_peers_have_ratios_near_one_and_skewed_peers_do_not() -> None:
    write_hosts(200)
    even = np.stack(shift_ratios(draw_sites(LAYOUT)))
    skewed = np.stack(shift_ratios(draw_sites(_under("strongly_skewed_mix"))))
    assert np.max(np.abs(even - 1)) < 0.5
    assert np.max(np.abs(skewed - 1)) > 2


def test_the_sites_are_described_by_rank_distance_and_recovery() -> None:
    write_hosts(400)
    standard, full, benign = (
        describe_sites(_under(name, peers))
        for name, peers in (("standard", 4), ("full_rank", 6), ("standard", 4))
    )
    assert (standard.codes.rank, standard.codes.smallest_distance) == (9, 0)
    assert standard.recoverable_classes == 8
    assert standard.unshifted_gap > 0.05
    assert (full.codes.rank, full.codes.smallest_distance) == (10, 2)
    assert (full.recoverable_classes, full.unshifted_gap) == (10, pytest.approx(0, abs=1e-3))
    assert benign.benign_share == pytest.approx(0.1)
    change_study("datasets", "ton_iot", "most_flows_per_class", value=100)
    change_study("sites", "fewest_attack_flows", value=1)
    report = describe_sites(_under("mostly_benign"))
    assert report.benign_share == pytest.approx(0.9, abs=0.01)
