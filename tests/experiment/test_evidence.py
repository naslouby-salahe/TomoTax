import numpy as np
import pytest

from tests.support.federations import shorten_training
from tests.support.layouts import standard_layout
from tests.support.raw_data import write_hosts
from tests.support.workspace import runtime_text, write_runtime_config
from tomotax.attacks.plans import AttackPlan
from tomotax.datasets.sites import SiteDraw, draw_sites
from tomotax.experiment import evidence
from tomotax.experiment.evidence import shared_evidence
from tomotax.experiment.units import WorkUnit
from tomotax.learning.probe import GatheredEvidence, SharedEvidence
from tomotax.types import Attack, Method, Seed, SiteCount, TrainingPart

LAYOUT = standard_layout()
UNIT = WorkUnit(layout=LAYOUT, method=Method.TOMOTAX, attack=None)


def _refuse(
    _draw: SiteDraw, seed: Seed, _attack: AttackPlan | None, without: TrainingPart | None
) -> GatheredEvidence:
    raise AssertionError(f"seed {seed} without {without} was trained again")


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


def test_another_number_of_tree_threads_trains_again(monkeypatch: pytest.MonkeyPatch) -> None:
    draw, _ = _first_run()
    write_runtime_config(runtime_text({"cpu_threads": 2}))
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    with pytest.raises(AssertionError, match="trained again"):
        shared_evidence(UNIT, draw)


@pytest.mark.parametrize(
    ("method", "part"),
    [
        (Method.NO_REPRESENTATION_GATE, TrainingPart.REPRESENTATION_GATE),
        (Method.NO_GATE_OR_PEER_HEADS, TrainingPart.REPRESENTATION_GATE),
        (Method.NO_UPDATE_CLIPPING, TrainingPart.UPDATE_CLIPPING),
        (Method.NO_PRIOR_ADJUSTMENT, TrainingPart.PRIOR_ADJUSTMENT),
    ],
)
def test_a_change_of_the_shared_training_is_trained_apart(
    monkeypatch: pytest.MonkeyPatch, method: Method, part: TrainingPart
) -> None:
    draw, _ = _first_run()
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    with pytest.raises(AssertionError, match=part):
        shared_evidence(UNIT.model_copy(update={"method": method}), draw)


def test_every_other_method_reuses_the_stored_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    draw, _ = _first_run()
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    trained_apart = {
        Method.NO_REPRESENTATION_GATE,
        Method.NO_GATE_OR_PEER_HEADS,
        Method.PRODUCT_FROM_PEER_TREES,
        Method.NO_UPDATE_CLIPPING,
        Method.NO_PRIOR_ADJUSTMENT,
    }
    for method in set(Method) - trained_apart:
        assert shared_evidence(UNIT.model_copy(update={"method": method}), draw).test.peers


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
    with pytest.raises(AssertionError, match="trained again"):
        shared_evidence(UNIT.model_copy(update={"attack": trained}), draw)
    more = LAYOUT.model_copy(update={"peers": SiteCount(8)})
    with pytest.raises(AssertionError, match="trained again"):
        shared_evidence(UNIT.model_copy(update={"layout": more}), draw_sites(more))
