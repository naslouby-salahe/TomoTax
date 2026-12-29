from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tests.support.outcomes import SAMPLE
from tests.support.workspace import change_study, change_study_many
from tomotax.datasets.flows import CategoryCoverage
from tomotax.datasets.sites import (
    Federation,
    HeldOutFlows,
    HiddenLabels,
    PeerSite,
    RecipientSite,
    SiteDraw,
)
from tomotax.types import (
    ClassIndex,
    ClassName,
    FlowCount,
    FlowMatrix,
    GroupCount,
    GroupVector,
    ItemCount,
    Kibibytes,
    SiteName,
    TestExclusions,
)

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
    updates: dict[tuple[str, ...], object] = {
        ("representation", "rounds"): 1,
        ("representation", "hidden_width"): 16,
        ("representation", "embedding_width"): 8,
        ("representation", "calibration_epochs"): 2,
        ("compact_network", "epochs"): 2,
        ("centralized", "epochs"): 2,
        ("fedmt", "starting_epochs"): 1,
        ("fedmt", "recipient_epochs"): 1,
        ("fedmt", "peer_epochs"): 1,
        ("network_student", "epochs"): 2,
        ("deployment", "warm_up_flows"): 2,
        ("deployment", "timed_flows"): 5,
        ("experiments", "seeds", "development"): [0, 1],
        ("local_prior", "tree_shares"): [0, 1],
        ("stacking", "regression_strengths"): [0.5, 2],
        ("fusion", "prior_strengths"): [0.05, 0.5, 4.0],
        ("label_maps", "refinement_steps"): 1,
        ("label_maps", "refinement_shares"): [0, 0.5, 1],
    }
    for role in ("local", "peer", "student"):
        updates[("trees", role, "rounds")] = 5
    change_study_many(updates)


def flows_of(classes: list[int], seed: int) -> FlowMatrix:
    noise = np.random.default_rng(seed).normal(0, 0.3, (len(classes), 3))
    return (np.eye(3)[classes] * 3 + noise).astype(np.float32)


def small_views(peers: int) -> list[GroupVector]:
    return [np.array([0, 1, 1] if index % 2 == 0 else [0, 0, 1]) for index in range(peers)]


def small_federation(peers: int = 2, copies: int = 40) -> Federation:
    own, theirs = [0, 1, 2] * 5, [0, 1, 2] * copies
    return Federation(
        classes=tuple(map(ClassName, ("benign", "flood", "scan"))),
        benign=ClassIndex(0),
        critical=(ClassIndex(2),),
        recipient=RecipientSite(flows_of(own, 0), np.array(own), flows_of(theirs, 1)),
        peers=tuple(
            PeerSite(
                SiteName(f"site {index}"), flows_of(theirs, index + 2), view[theirs], GroupCount(2)
            )
            for index, view in enumerate(small_views(peers))
        ),
    )


NO_CATEGORIES = CategoryCoverage(retained_locally=ItemCount(0), displaced=ItemCount(0))


def small_draw(peers: int = 2, copies: int = 40) -> SiteDraw:
    classes = np.array([0, 1, 2] * copies)
    return SiteDraw(
        sample=SAMPLE,
        scaling=Kibibytes(1),
        coverage=NO_CATEGORIES,
        federation=small_federation(peers, copies),
        test=HeldOutFlows(flows_of([0, 1, 2] * 20, 99), np.array([0, 1, 2] * 20)),
        test_rows=np.arange(60),
        test_exclusions=TestExclusions(
            training_overlap=FlowCount(0), repeated_input_class=FlowCount(0)
        ),
        hidden=HiddenLabels(
            label_maps=tuple(np.eye(2)[view] for view in small_views(peers)),
            peer_classes=(classes,) * peers,
            unlabeled_classes=classes,
        ),
    )
