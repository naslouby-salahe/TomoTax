import numpy as np
import pytest

from tests.support.federations import shorten_training
from tests.support.raw_data import write_hosts
from tomotax.attacks.plans import AttackPlan
from tomotax.datasets.sites import SiteDraw, SiteLayout, draw_sites
from tomotax.experiment import evidence
from tomotax.experiment.evidence import shared_evidence
from tomotax.learning.probe import SharedEvidence
from tomotax.types import Attack, Dataset, LabelCount, Seed, SiteCount

LAYOUT = SiteLayout(dataset=Dataset.TON_IOT, labels=LabelCount(5), seed=Seed(0), peers=SiteCount(4))


def _refuse(_draw: SiteDraw, seed: Seed, _attack: AttackPlan | None) -> SharedEvidence:
    raise AssertionError(f"seed {seed} was trained again")


def _first_run() -> tuple[SiteDraw, SharedEvidence]:
    write_hosts(60)
    shorten_training(rounds=1)
    draw = draw_sites(LAYOUT)
    return draw, shared_evidence(LAYOUT, draw)


def test_stored_evidence_is_read_back_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    draw, first = _first_run()
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    second = shared_evidence(LAYOUT, draw)
    np.testing.assert_array_equal(first.test.embeddings, second.test.embeddings)
    for one, other in zip(first.unlabeled.peers, second.unlabeled.peers, strict=True):
        np.testing.assert_array_equal(one, other)
    assert first.peer_model_size == second.peer_model_size
    shorten_training(rounds=2)
    with pytest.raises(AssertionError, match="trained again"):
        shared_evidence(LAYOUT, draw)


def test_evidence_is_kept_apart_by_attack_and_number_of_peers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    draw, clean = _first_run()
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    rule = AttackPlan(kind=Attack.REGION_BACKDOOR, dishonest=SiteCount(1))
    bent = shared_evidence(LAYOUT, draw, rule)
    np.testing.assert_array_equal(clean.test.peers[0], bent.test.peers[0])
    assert not np.array_equal(clean.test.peers[1], bent.test.peers[1])
    trained = AttackPlan(kind=Attack.REVERSED_UPDATES, dishonest=SiteCount(1))
    with pytest.raises(AssertionError, match="trained again"):
        shared_evidence(LAYOUT, draw, trained)
    more = LAYOUT.model_copy(update={"peers": SiteCount(8)})
    with pytest.raises(AssertionError, match="trained again"):
        shared_evidence(more, draw_sites(more))
