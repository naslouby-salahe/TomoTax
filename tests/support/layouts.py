from tomotax.datasets.sites import SiteLayout
from tomotax.types import Condition, ConditionName, Dataset, LabelCount, Seed, SiteCount


def standard_layout(labels: int = 5, seed: int = 0) -> SiteLayout:
    return SiteLayout(
        dataset=Dataset.TON_IOT,
        condition=ConditionName(Condition.STANDARD),
        peers=SiteCount(4),
        labels=LabelCount(labels),
        seed=Seed(seed),
    )
