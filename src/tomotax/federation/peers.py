from dataclasses import dataclass, replace

import numpy as np

from tomotax.attacks.plans import AttackPlan
from tomotax.config import study_config
from tomotax.datasets.sites import PeerSite, SiteDraw
from tomotax.federation.communication import head_size, round_traffic
from tomotax.federation.rounds import SharedModel, train_shared_model
from tomotax.learning.local_prior import (
    OwnLabels,
    OwnModels,
    fit_own_models,
    held_out_opinions,
)
from tomotax.learning.probe import (
    EmbeddedLabels,
    FlowEvidence,
    GatheredEvidence,
    GatheredFlows,
    PeerAnswers,
    SharedEvidence,
)
from tomotax.learning.representation import SiteTask
from tomotax.learning.trees import LabeledFlows, TreeModel, balanced_weights, train_trees
from tomotax.runtime.logs import stage, step
from tomotax.types import (
    ClassCount,
    EmbeddingMatrix,
    FlowMatrix,
    ItemCount,
    Kibibytes,
    Probabilities,
    Seed,
    Share,
    SiteCount,
    TrainingChange,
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


@dataclass(frozen=True, slots=True)
class TrainedModels:
    shared: SharedModel
    peer_trees: tuple[TreeModel, ...]
    own: OwnModels


def _own_flow_answers(models: TrainedModels, peers: tuple[PeerSite, ...]) -> list[PeerAnswers]:
    trained = zip(peers, models.shared.peers, models.peer_trees, strict=True)
    return [
        PeerAnswers(
            head_probabilities(task, models.shared.embed(peer.flows)), trees.predict(peer.flows)
        )
        for peer, task, trees in trained
    ]


def _collect(models: TrainedModels, flows: FlowMatrix) -> GatheredFlows:
    embeddings = models.shared.embed(flows)
    return GatheredFlows(
        embeddings=embeddings,
        own=models.own.predict(flows, embeddings),
        peers=tuple(
            PeerAnswers(head_probabilities(task, embeddings), tree.predict(flows))
            for task, tree in zip(models.shared.peers, models.peer_trees, strict=True)
        ),
    )


@stage
def gather_evidence(
    draw: SiteDraw,
    seed: Seed,
    attack: AttackPlan | None = None,
    change: TrainingChange | None = None,
) -> GatheredEvidence:
    recipient = draw.federation.recipient
    model = train_shared_model(draw.federation, seed, attack, change)
    trees = tuple(train_peer_trees(peer, seed) for peer in draw.federation.peers)
    embedded = EmbeddedLabels(
        model.embed(recipient.labeled),
        recipient.classes,
        ClassCount(len(draw.federation.classes)),
    )
    labels = OwnLabels(recipient.labeled, embedded)
    models = TrainedModels(model, trees, fit_own_models(labels, seed))
    return GatheredEvidence(
        labeled=replace(_collect(models, recipient.labeled), own=held_out_opinions(labels, seed)),
        unlabeled=_collect(models, recipient.unlabeled),
        test=_collect(models, draw.test.flows),
        own_flows=tuple(_own_flow_answers(models, draw.federation.peers)),
        round_traffic=round_traffic(
            ItemCount(model.backbone.weights().numel()), SiteCount(len(model.peers))
        ),
        heads_size=Kibibytes(sum(map(head_size, model.peers))),
        trees_size=Kibibytes(sum(part.size() for part in trees)),
    )


def _blend_each(answers: tuple[PeerAnswers, ...], share: Share) -> tuple[Probabilities, ...]:
    return tuple(blend(found.heads, found.trees, share) for found in answers)


def _blend_flows(gathered: GatheredFlows, tree_share: Share) -> FlowEvidence:
    return FlowEvidence(
        embeddings=gathered.embeddings,
        own=gathered.own,
        peers=_blend_each(gathered.peers, tree_share),
    )


@step
def blend_evidence(gathered: GatheredEvidence, tree_share: Share) -> SharedEvidence:
    heads = gathered.heads_size if tree_share < 1 else 0
    trees = gathered.trees_size if tree_share > 0 else 0
    return SharedEvidence(
        labeled=_blend_flows(gathered.labeled, tree_share),
        unlabeled=_blend_flows(gathered.unlabeled, tree_share),
        test=_blend_flows(gathered.test, tree_share),
        own_flows=_blend_each(gathered.own_flows, tree_share),
        round_traffic=gathered.round_traffic,
        peer_model_size=Kibibytes(trees + heads),
    )
