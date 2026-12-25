import numpy as np

from tomotax.config import study_config
from tomotax.datasets.sites import PeerSite, SiteDraw
from tomotax.federation.communication import head_size, round_traffic
from tomotax.federation.rounds import SharedModel, train_shared_model
from tomotax.learning.probe import FlowEvidence, SharedEvidence
from tomotax.learning.representation import SiteTask
from tomotax.learning.trees import LabeledFlows, TreeModel, balanced_weights, train_trees
from tomotax.runtime.logs import stage, step
from tomotax.types import (
    ClassCount,
    EmbeddingMatrix,
    FlowMatrix,
    Kibibytes,
    Probabilities,
    Seed,
    Share,
    TreeRole,
)


@step
def train_peer_trees(peer: PeerSite, seed: Seed) -> TreeModel:
    training = LabeledFlows(
        flows=peer.flows,
        classes=peer.groups,
        weights=balanced_weights(peer.groups),
        class_count=ClassCount(peer.group_count),
    )
    return train_trees(TreeRole.PEER, training, seed)


def head_probabilities(task: SiteTask, embeddings: EmbeddingMatrix) -> Probabilities:
    import torch

    placed = torch.as_tensor(embeddings, dtype=torch.float32).to(task.flows.device)
    with torch.no_grad():
        found = task.head.score(placed).double().softmax(dim=-1)
    return np.asarray(found.cpu(), dtype=np.float64)


def blend(heads: Probabilities, trees: Probabilities, share: Share) -> Probabilities:
    lowest = study_config().peer_models.smallest_probability
    safe = np.maximum(trees, lowest)
    mixed = (1 - share) * heads + share * safe / safe.sum(axis=1, keepdims=True)
    return mixed / mixed.sum(axis=1, keepdims=True)


def _collect(model: SharedModel, trees: tuple[TreeModel, ...], flows: FlowMatrix) -> FlowEvidence:
    embeddings = model.embed(flows)
    share = study_config().peer_models.tree_share
    return FlowEvidence(
        embeddings=embeddings,
        peers=tuple(
            blend(head_probabilities(task, embeddings), tree.predict(flows), share)
            for task, tree in zip(model.peers, trees, strict=True)
        ),
    )


@stage
def gather_evidence(draw: SiteDraw, seed: Seed) -> SharedEvidence:
    recipient = draw.federation.recipient
    model = train_shared_model(draw.federation, seed)
    trees = tuple(train_peer_trees(peer, seed) for peer in draw.federation.peers)
    return SharedEvidence(
        labeled=_collect(model, trees, recipient.labeled),
        unlabeled=_collect(model, trees, recipient.unlabeled),
        test=_collect(model, trees, draw.test.flows),
        round_traffic=round_traffic(model),
        peer_model_size=Kibibytes(
            sum(part.size() for part in trees) + sum(map(head_size, model.peers))
        ),
    )
