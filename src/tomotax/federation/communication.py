from tomotax.config import study_config
from tomotax.federation.rounds import SharedModel
from tomotax.types import Kibibytes, Unit


def round_traffic(model: SharedModel) -> Kibibytes:
    exchanges = 2 * study_config().representation.rounds * len(model.peers)
    weights = model.backbone.weights().numel()
    return Kibibytes(exchanges * weights * Unit.BYTES_PER_WEIGHT / Unit.BYTES_PER_KIBIBYTE)
