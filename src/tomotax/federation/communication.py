from tomotax.config import study_config
from tomotax.federation.rounds import SharedModel
from tomotax.learning.representation import SiteTask
from tomotax.types import ItemCount, Kibibytes, Unit


def _weight_size(weights: ItemCount) -> Kibibytes:
    return Kibibytes(weights * Unit.BYTES_PER_WEIGHT / Unit.BYTES_PER_KIBIBYTE)


def head_size(task: SiteTask) -> Kibibytes:
    return _weight_size(ItemCount(sum(part.numel() for part in task.head.parameters())))


def round_traffic(model: SharedModel) -> Kibibytes:
    exchanges = 2 * study_config().representation.rounds * len(model.peers)
    return _weight_size(ItemCount(exchanges * model.backbone.weights().numel()))
