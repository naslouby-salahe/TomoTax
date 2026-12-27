from tomotax.baselines.centralized import train_centralized_network, train_centralized_trees
from tomotax.baselines.fedmt import train_fedmt
from tomotax.baselines.local import train_local_network, train_local_trees
from tomotax.datasets.sites import SiteDraw
from tomotax.experiment.peer_methods import PeerWork, Prediction, predict_with_peers
from tomotax.experiment.units import WorkUnit
from tomotax.federation.communication import weight_size
from tomotax.runtime.logs import step
from tomotax.types import ClassCount, ItemCount, Kibibytes, Method, Unit


class PredictionBatch:
    def __init__(self, draw: SiteDraw) -> None:
        self.draw: SiteDraw = draw
        self.peers: PeerWork = PeerWork(draw)


@step
def predict_test_flows(unit: WorkUnit, draw: SiteDraw, work: PeerWork | None = None) -> Prediction:
    recipient, flows = draw.federation.recipient, draw.test.flows
    classes, seed = ClassCount(len(draw.federation.classes)), unit.layout.seed
    match unit.method:
        case Method.LOCAL_NETWORK:
            found = train_local_network(recipient, classes, seed).predict(flows)
        case Method.LOCAL_TREES:
            found = train_local_trees(recipient, classes, seed).predict(flows)
        case Method.CENTRALIZED_NETWORK:
            found = train_centralized_network(draw.federation, draw.hidden, seed).predict(flows)
        case Method.CENTRALIZED_TREES:
            found = train_centralized_trees(draw.federation, draw.hidden, seed).predict(flows)
        case Method.FEDMT:
            result = train_fedmt(draw.federation, seed)
            weights = ItemCount(result.detector.weights().numel() * result.transfers)
            return Prediction(result.detector.predict(flows), weight_size(weights))
        case _:
            return predict_with_peers(unit, draw, work)
    return Prediction(found, Kibibytes(0))


def pooling_traffic(draw: SiteDraw, method: Method) -> Kibibytes:
    if method not in {Method.CENTRALIZED_NETWORK, Method.CENTRALIZED_TREES}:
        return Kibibytes(0)
    uploads = zip(draw.federation.peers, draw.hidden.peer_classes, strict=True)
    return Kibibytes(
        sum(peer.flows.nbytes + labels.nbytes for peer, labels in uploads) / Unit.BYTES_PER_KIBIBYTE
    )
