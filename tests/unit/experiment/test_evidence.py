from dataclasses import replace

import numpy as np
import pytest

from tests.support.federations import shorten_training
from tests.support.layouts import standard_layout
from tests.support.raw_data import write_hosts
from tests.support.workspace import change_runtime, change_study
from tomotax.datasets.sites import SiteDraw, draw_sites
from tomotax.experiment import evidence
from tomotax.experiment.evidence import shared_evidence
from tomotax.experiment.units import WorkUnit, evidence_source
from tomotax.federation.attacks import AttackPlan
from tomotax.learning.probe import GatheredEvidence, SharedEvidence
from tomotax.types import Attack, EvidenceSource, Method, Seed, SiteCount, TrainingChange

LAYOUT = standard_layout()
UNIT = WorkUnit(layout=LAYOUT, method=Method.WITH_SHARED_PROBE, attack=None)
TREE_UNIT = WorkUnit(layout=LAYOUT, method=Method.TOMOTAX, attack=None)


def _refuse(
    _draw: SiteDraw, seed: Seed, _attack: AttackPlan | None, change: TrainingChange | None
) -> GatheredEvidence:
    raise AssertionError(f"seed {seed} change {change} was trained again")


def _refuse_trees(_draw: SiteDraw, seed: Seed) -> SharedEvidence:
    raise AssertionError(f"tree seed {seed} was trained again")


def _first_run() -> tuple[SiteDraw, SharedEvidence]:
    write_hosts(60)
    shorten_training(rounds=1)
    draw = draw_sites(LAYOUT)
    return draw, shared_evidence(UNIT, draw)


def test_stored_evidence_is_read_back_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    draw, first = _first_run()
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    second = shared_evidence(UNIT, draw)
    np.testing.assert_array_equal(first.test.embeddings, second.test.embeddings)
    for one, other in zip(first.unlabeled.peers, second.unlabeled.peers, strict=True):
        np.testing.assert_array_equal(one, other)
    for one, other in zip(first.own_flows, second.own_flows, strict=True):
        np.testing.assert_array_equal(one, other)
    assert first.peer_model_size == second.peer_model_size
    shorten_training(rounds=2)
    with pytest.raises(AssertionError, match="trained again"):
        shared_evidence(UNIT, draw)


def test_tree_evidence_is_reused_and_ignores_reversed_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_hosts(60)
    shorten_training(rounds=1)
    draw = draw_sites(LAYOUT)
    first = shared_evidence(TREE_UNIT, draw)
    assert first.round_traffic == 0
    monkeypatch.setattr(evidence, "gather_tree_evidence", _refuse_trees)
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    second = shared_evidence(TREE_UNIT, draw)
    np.testing.assert_array_equal(first.test.own.grown, second.test.own.grown)
    reversed_plan = AttackPlan(kind=Attack.REVERSED_UPDATES, dishonest=SiteCount(1))
    immune = shared_evidence(TREE_UNIT.model_copy(update={"attack": reversed_plan}), draw)
    np.testing.assert_array_equal(first.test.peers[0], immune.test.peers[0])
    change_runtime("cpu_threads", value=2)
    with pytest.raises(AssertionError, match="tree seed"):
        shared_evidence(TREE_UNIT, draw)


def test_another_number_of_tree_threads_trains_again(monkeypatch: pytest.MonkeyPatch) -> None:
    draw, _ = _first_run()
    change_runtime("cpu_threads", value=2)
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    with pytest.raises(AssertionError, match="trained again"):
        shared_evidence(UNIT, draw)


@pytest.mark.parametrize(
    ("method", "change"),
    [
        (Method.WITH_REPRESENTATION_GATE, TrainingChange.WITH_REPRESENTATION_GATE),
        (Method.NO_UPDATE_CLIPPING, TrainingChange.WITHOUT_UPDATE_CLIPPING),
        (Method.NO_PRIOR_ADJUSTMENT, TrainingChange.WITHOUT_PRIOR_ADJUSTMENT),
    ],
)
def test_a_change_of_the_shared_training_is_trained_apart(
    monkeypatch: pytest.MonkeyPatch, method: Method, change: TrainingChange
) -> None:
    draw, _ = _first_run()
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    variant = UNIT.model_copy(update={"method": method})
    with pytest.raises(AssertionError, match=change):
        shared_evidence(variant, draw)


def test_every_other_method_reuses_the_stored_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    draw, _ = _first_run()
    _ = shared_evidence(TREE_UNIT, draw)
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    monkeypatch.setattr(evidence, "gather_tree_evidence", _refuse_trees)
    trained_apart = {
        Method.WITH_REPRESENTATION_GATE,
        Method.NO_UPDATE_CLIPPING,
        Method.NO_PRIOR_ADJUSTMENT,
    }
    for method in set(Method) - trained_apart:
        assert shared_evidence(UNIT.model_copy(update={"method": method}), draw).test.peers
    assert evidence_source(Method.TOMOTAX) is EvidenceSource.TREES
    assert evidence_source(Method.WITH_SHARED_PROBE) is EvidenceSource.SHARED


def test_evidence_is_kept_apart_by_attack_and_number_of_peers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    draw, clean = _first_run()
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    rule = AttackPlan(kind=Attack.REGION_BACKDOOR, dishonest=SiteCount(1))
    bent = shared_evidence(UNIT.model_copy(update={"attack": rule}), draw)
    np.testing.assert_array_equal(clean.test.peers[0], bent.test.peers[0])
    assert not np.array_equal(clean.test.peers[1], bent.test.peers[1])
    trained = AttackPlan(kind=Attack.REVERSED_UPDATES, dishonest=SiteCount(1))
    attacked = UNIT.model_copy(update={"attack": trained})
    with pytest.raises(AssertionError, match="trained again"):
        shared_evidence(attacked, draw)
    more = LAYOUT.model_copy(update={"peers": SiteCount(8)})
    larger = UNIT.model_copy(update={"layout": more})
    expanded = draw_sites(more)
    with pytest.raises(AssertionError, match="trained again"):
        shared_evidence(larger, expanded)


def test_changing_label_folds_invalidates_tree_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(60)
    shorten_training(rounds=1)
    draw = draw_sites(LAYOUT)
    change_study("probe", "most_folds", value=3)
    shared_evidence(TREE_UNIT, draw)
    monkeypatch.setattr(evidence, "gather_tree_evidence", _refuse_trees)
    change_study("probe", "most_folds", value=2)
    with pytest.raises(AssertionError, match="tree seed"):
        shared_evidence(TREE_UNIT, draw)


@pytest.mark.parametrize("unit", [UNIT, TREE_UNIT])
def test_a_changed_partition_invalidates_cached_evidence(
    monkeypatch: pytest.MonkeyPatch, unit: WorkUnit
) -> None:
    write_hosts(60)
    shorten_training(rounds=1)
    draw = draw_sites(LAYOUT)
    shared_evidence(unit, draw)
    changed = draw.sample.model_copy(update={"partition": "f" * 64})
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    monkeypatch.setattr(evidence, "gather_tree_evidence", _refuse_trees)
    altered = replace(draw, sample=changed)
    with pytest.raises(AssertionError, match="trained again"):
        shared_evidence(unit, altered)
