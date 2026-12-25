import numpy as np
import pytest

from tests.support.federations import shorten_training
from tests.support.raw_data import write_hosts
from tomotax.datasets.sites import SiteDraw, SiteLayout, draw_sites
from tomotax.experiment import evidence
from tomotax.experiment.evidence import shared_evidence
from tomotax.learning.probe import SharedEvidence
from tomotax.types import Dataset, LabelCount, Seed

LAYOUT = SiteLayout(dataset=Dataset.TON_IOT, labels=LabelCount(5), seed=Seed(0))


def _refuse(_draw: SiteDraw, seed: Seed) -> SharedEvidence:
    raise AssertionError(f"seed {seed} was trained again")


def test_stored_evidence_is_read_back_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    write_hosts(60)
    shorten_training(rounds=1)
    draw = draw_sites(LAYOUT)
    first = shared_evidence(LAYOUT, draw)
    monkeypatch.setattr(evidence, "gather_evidence", _refuse)
    second = shared_evidence(LAYOUT, draw)
    np.testing.assert_array_equal(first.test.embeddings, second.test.embeddings)
    for one, other in zip(first.unlabeled.peers, second.unlabeled.peers, strict=True):
        np.testing.assert_array_equal(one, other)
    assert first.peer_model_size == second.peer_model_size
    shorten_training(rounds=2)
    with pytest.raises(AssertionError, match="trained again"):
        shared_evidence(LAYOUT, draw)
