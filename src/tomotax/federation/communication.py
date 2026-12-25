from tomotax.config import study_config
from tomotax.learning.representation import SiteTask
from tomotax.types import ItemCount, Kibibytes, SiteCount, Unit


def _weight_size(weights: ItemCount) -> Kibibytes:
    return Kibibytes(weights * Unit.BYTES_PER_WEIGHT / Unit.BYTES_PER_KIBIBYTE)


def head_size(task: SiteTask) -> Kibibytes:
    return _weight_size(ItemCount(sum(part.numel() for part in task.head.parameters())))


def round_traffic(shared: ItemCount, peers: SiteCount) -> Kibibytes:
    return _weight_size(ItemCount(2 * study_config().representation.rounds * peers * shared))
