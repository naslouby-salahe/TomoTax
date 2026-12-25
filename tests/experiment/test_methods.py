import numpy as np

from tests.support.federations import shorten_study
from tests.support.raw_data import write_hosts
from tomotax.datasets.sites import SiteLayout, draw_sites
from tomotax.experiment.methods import predict_test_flows
from tomotax.experiment.peer_methods import WorkUnit
from tomotax.types import Dataset, LabelCount, Method, Seed, SiteCount


def test_only_methods_that_use_peers_exchange_data() -> None:
    write_hosts(60)
    shorten_study()
    layout = SiteLayout(
        dataset=Dataset.TON_IOT, labels=LabelCount(5), seed=Seed(0), peers=SiteCount(4)
    )
    draw = draw_sites(layout)
    found = {
        method: predict_test_flows(WorkUnit(layout=layout, method=method, attack=None), draw)
        for method in Method
    }
    for prediction in found.values():
        assert prediction.probabilities.shape == (len(draw.test.classes), 10)
        np.testing.assert_allclose(prediction.probabilities.sum(axis=1), 1)
    assert found[Method.LOCAL_TREES].exchanged == found[Method.LOCAL_NETWORK].exchanged == 0
    assert found[Method.STACKING].exchanged > found[Method.SHARED_REPRESENTATION].exchanged > 0
