from tests.support.federations import shorten_training, small_federation
from tomotax.federation.communication import head_size, round_traffic
from tomotax.federation.rounds import train_shared_model
from tomotax.types import Seed


def test_every_round_sends_the_backbone_to_each_peer_and_back() -> None:
    shorten_training(rounds=3)
    model = train_shared_model(small_federation(), Seed(0))
    weights = model.backbone.weights().numel()
    assert round_traffic(model) == 3 * 2 * 2 * weights * 4 / 1024


def test_a_head_counts_its_weights_offsets_and_scale() -> None:
    shorten_training()
    model = train_shared_model(small_federation(), Seed(0))
    assert head_size(model.peers[0]) == (8 * 2 + 2 + 1) * 4 / 1024
