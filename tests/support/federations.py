from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tests.support.workspace import change_study
from tomotax.datasets.sites import Federation, PeerSite, RecipientSite
from tomotax.types import ClassIndex, ClassName, FlowMatrix, GroupCount, SiteName

if TYPE_CHECKING:
    from torch import Tensor


def tensor(*values: float) -> Tensor:
    import torch

    return torch.tensor(values, dtype=torch.float32)


def array(values: Tensor) -> FlowMatrix:
    return np.asarray(values.detach().cpu(), dtype=np.float32)


def shorten_training(rounds: int = 2) -> None:
    change_study("representation", "rounds", value=rounds)
    change_study("representation", "hidden_width", value=16)
    change_study("representation", "embedding_width", value=8)


def shorten_study() -> None:
    shorten_training(rounds=1)
    for role in ("local", "peer", "student"):
        change_study("trees", role, "rounds", value=5)
    change_study("experiments", "development_seeds", value=[0, 1])
    change_study("local_prior", "tree_shares", value=[0, 1])
    change_study("stacking", "regression_strengths", value=[0.5, 2])


def flows_of(classes: list[int], seed: int) -> FlowMatrix:
    noise = np.random.default_rng(seed).normal(0, 0.3, (len(classes), 3))
    return (np.eye(3)[classes] * 3 + noise).astype(np.float32)


def small_federation() -> Federation:
    own, theirs = [0, 1, 2] * 5, [0, 1, 2] * 40
    groups = (np.array([0, 1, 1]), np.array([0, 0, 1]))
    return Federation(
        classes=tuple(map(ClassName, ("benign", "flood", "scan"))),
        benign=ClassIndex(0),
        critical=(ClassIndex(2),),
        recipient=RecipientSite(flows_of(own, 0), np.array(own), flows_of(theirs, 1)),
        peers=tuple(
            PeerSite(
                SiteName(f"site {index}"), flows_of(theirs, index + 2), view[theirs], GroupCount(2)
            )
            for index, view in enumerate(groups)
        ),
    )
