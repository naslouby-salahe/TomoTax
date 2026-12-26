import numpy as np

from tests.support.federations import shorten_study, small_draw
from tests.support.layouts import standard_layout
from tests.support.raw_data import write_hosts
from tomotax.datasets.sites import draw_sites
from tomotax.experiment.methods import pooling_traffic, predict_test_flows
from tomotax.experiment.units import WorkUnit
from tomotax.types import Method


def test_model_exchange_excludes_shared_scaling_and_pooled_records() -> None:
    write_hosts(60)
    shorten_study()
    layout = standard_layout()
    draw = draw_sites(layout)
    found = {
        method: predict_test_flows(WorkUnit(layout=layout, method=method, attack=None), draw)
        for method in Method
    }
    for prediction in found.values():
        assert prediction.probabilities.shape == (len(draw.test.classes), 10)
        np.testing.assert_allclose(prediction.probabilities.sum(axis=1), 1)
    assert found[Method.LOCAL_TREES].exchanged == found[Method.LOCAL_NETWORK].exchanged == 0
    assert found[Method.CENTRALIZED_TREES].exchanged == 0
    assert 0 < found[Method.TOMOTAX].exchanged < found[Method.WITH_SHARED_PROBE].exchanged
    assert found[Method.STACKING].exchanged > found[Method.SHARED_REPRESENTATION].exchanged > 0


def test_only_pooled_references_upload_peer_rows_and_fine_labels() -> None:
    draw = small_draw(peers=3)
    uploads = zip(draw.federation.peers, draw.hidden.peer_classes, strict=True)
    payload = b"".join(peer.flows.tobytes() + labels.tobytes() for peer, labels in uploads)
    for method in Method:
        expected = (
            len(payload) if method in {Method.CENTRALIZED_TREES, Method.CENTRALIZED_NETWORK} else 0
        )
        assert pooling_traffic(draw, method) * 1024 == expected
