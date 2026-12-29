from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from tomotax.config import (
    AggregationSettings,
    DatasetSettings,
    DeviceDatasetSettings,
    PoisoningSettings,
    ProbeSettings,
    RepresentationSettings,
    SiteSettings,
    TreeSettings,
    runtime_settings,
    study_config,
)
from tomotax.datasets.sites import SiteDraw, SiteLayout
from tomotax.datasets.taxonomies import SiteCondition, site_condition
from tomotax.experiment.units import WorkUnit, evidence_source, peer_tree_share, training_change
from tomotax.federation.attacks import AttackPlan, bend_answers
from tomotax.federation.peers import blend_evidence, gather_evidence, gather_tree_evidence
from tomotax.learning.probe import (
    FlowEvidence,
    GatheredEvidence,
    GatheredFlows,
    OwnOpinions,
    PeerAnswers,
    SharedEvidence,
)
from tomotax.paths import attack_source_files, training_source_files
from tomotax.runtime.logs import step
from tomotax.runtime.storage import code_digest, reuse_arrays
from tomotax.types import (
    ArrayName,
    CachedStage,
    EvidencePart,
    EvidenceSource,
    FileDigest,
    FoldCount,
    FrozenRecord,
    Kibibytes,
    Probabilities,
    SampleIdentity,
    Seed,
    Share,
    SiteCount,
    SiteIndex,
    StoredArray,
    ThreadCount,
    TorchDevice,
    TrainingChange,
    TreeRole,
)


class PoisoningInputs(FrozenRecord):
    plan: AttackPlan
    code: FileDigest
    settings: PoisoningSettings


class TreeEvidenceInputs(FrozenRecord):
    layout: SiteLayout
    condition: SiteCondition
    sample: SampleIdentity
    code: FileDigest
    tree_threads: ThreadCount
    dataset: DatasetSettings | DeviceDatasetSettings
    seeds: tuple[Seed, ...]
    sites: SiteSettings
    most_folds: FoldCount
    trees: TreeSettings
    local_trees: TreeSettings
    poisoning: PoisoningInputs | None


class EvidenceInputs(FrozenRecord):
    grown: TreeEvidenceInputs
    change: TrainingChange | None
    device: TorchDevice
    representation: RepresentationSettings
    aggregation: AggregationSettings
    probe: ProbeSettings


def _tree_evidence_inputs(unit: WorkUnit, sample: SampleIdentity) -> TreeEvidenceInputs:
    layout, attack, settings = unit.layout, unit.trained_attack(), study_config()
    poisoning = None
    if attack is not None:
        code = code_digest(attack_source_files())
        poisoning = PoisoningInputs(plan=attack, code=code, settings=settings.poisoning)
    return TreeEvidenceInputs(
        layout=layout,
        condition=site_condition(layout.dataset, layout.condition),
        sample=sample,
        code=code_digest(training_source_files()),
        tree_threads=runtime_settings().cpu_threads,
        dataset=settings.datasets[layout.dataset],
        seeds=settings.experiments.chosen_seeds(),
        sites=settings.sites,
        most_folds=settings.probe.most_folds,
        trees=settings.trees[TreeRole.PEER],
        local_trees=settings.trees[TreeRole.LOCAL],
        poisoning=poisoning,
    )


def _evidence_inputs(unit: WorkUnit, sample: SampleIdentity) -> EvidenceInputs:
    settings = study_config()
    return EvidenceInputs(
        grown=_tree_evidence_inputs(unit, sample),
        change=training_change(unit.method),
        device=runtime_settings().device,
        representation=settings.representation,
        aggregation=settings.aggregation,
        probe=settings.probe,
    )


def _name(flows: EvidencePart, part: EvidencePart, index: SiteIndex | None = None) -> ArrayName:
    return ArrayName(f"{flows}_{part}" if index is None else f"{flows}_{part}_{index}")


@dataclass(frozen=True, slots=True)
class _Archive:
    arrays: Mapping[ArrayName, StoredArray]
    peers: SiteCount

    def scores(self, name: ArrayName) -> Probabilities:
        return np.asarray(self.arrays[name], dtype=np.float64)

    def size(self, part: EvidencePart) -> Kibibytes:
        return Kibibytes(np.sum(self.scores(ArrayName(part))))

    def each_peer(self, flows: EvidencePart, part: EvidencePart) -> tuple[Probabilities, ...]:
        return tuple(
            self.scores(_name(flows, part, SiteIndex(index))) for index in range(self.peers)
        )

    def answers(self, flows: EvidencePart) -> tuple[PeerAnswers, ...]:
        heads = self.each_peer(flows, EvidencePart.PEER_HEAD)
        return tuple(map(PeerAnswers, heads, self.each_peer(flows, EvidencePart.PEER_TREES)))

    def gathered(self, flows: EvidencePart) -> GatheredFlows:
        return GatheredFlows(
            embeddings=self.scores(_name(flows, EvidencePart.EMBEDDINGS)),
            own=OwnOpinions(
                self.scores(_name(flows, EvidencePart.PROBED)),
                self.scores(_name(flows, EvidencePart.GROWN)),
            ),
            peers=self.answers(flows),
        )

    def grown(self, flows: EvidencePart) -> FlowEvidence:
        own = self.scores(_name(flows, EvidencePart.GROWN))
        return FlowEvidence(
            embeddings=np.empty((len(own), 0), dtype=np.float64),
            own=OwnOpinions(own, own),
            peers=self.each_peer(flows, EvidencePart.PEER_TREES),
        )


def _pack(evidence: GatheredEvidence) -> dict[ArrayName, StoredArray]:
    arrays: dict[ArrayName, StoredArray] = {
        ArrayName(EvidencePart.ROUND_TRAFFIC): np.array([evidence.round_traffic]),
        ArrayName(EvidencePart.HEADS_SIZE): np.array([evidence.heads_size]),
        ArrayName(EvidencePart.TREES_SIZE): np.array([evidence.trees_size]),
    }
    parts = {
        EvidencePart.LABELED: evidence.labeled,
        EvidencePart.UNLABELED: evidence.unlabeled,
        EvidencePart.TEST: evidence.test,
    }
    for flows, found in parts.items():
        arrays[_name(flows, EvidencePart.EMBEDDINGS)] = found.embeddings
        arrays[_name(flows, EvidencePart.PROBED)] = found.own.probed
        arrays[_name(flows, EvidencePart.GROWN)] = found.own.grown
    answers = {flows: found.peers for flows, found in parts.items()}
    for flows, peers in {**answers, EvidencePart.OWN_FLOWS: evidence.own_flows}.items():
        for index, peer in enumerate(peers):
            arrays[_name(flows, EvidencePart.PEER_HEAD, SiteIndex(index))] = peer.heads
            arrays[_name(flows, EvidencePart.PEER_TREES, SiteIndex(index))] = peer.trees
    return arrays


def _pack_grown(evidence: SharedEvidence) -> dict[ArrayName, StoredArray]:
    arrays: dict[ArrayName, StoredArray] = {
        ArrayName(EvidencePart.ROUND_TRAFFIC): np.array([evidence.round_traffic]),
        ArrayName(EvidencePart.TREES_SIZE): np.array([evidence.peer_model_size]),
        _name(EvidencePart.LABELED, EvidencePart.GROWN): evidence.labeled.own.grown,
        _name(EvidencePart.UNLABELED, EvidencePart.GROWN): evidence.unlabeled.own.grown,
        _name(EvidencePart.TEST, EvidencePart.GROWN): evidence.test.own.grown,
    }
    for flows, peers in (
        (EvidencePart.LABELED, evidence.labeled.peers),
        (EvidencePart.UNLABELED, evidence.unlabeled.peers),
        (EvidencePart.TEST, evidence.test.peers),
        (EvidencePart.OWN_FLOWS, evidence.own_flows),
    ):
        for index, answers in enumerate(peers):
            arrays[_name(flows, EvidencePart.PEER_TREES, SiteIndex(index))] = answers
    return arrays


@step
def gathered_evidence(unit: WorkUnit, draw: SiteDraw) -> GatheredEvidence:
    attack, change = unit.trained_attack(), training_change(unit.method)
    arrays = reuse_arrays(
        CachedStage.EVIDENCE,
        _evidence_inputs(unit, draw.sample),
        lambda: _pack(gather_evidence(draw, unit.layout.seed, attack, change)),
    )
    stored = _Archive(arrays, SiteCount(len(draw.federation.peers)))
    return GatheredEvidence(
        labeled=stored.gathered(EvidencePart.LABELED),
        unlabeled=stored.gathered(EvidencePart.UNLABELED),
        test=stored.gathered(EvidencePart.TEST),
        own_flows=stored.answers(EvidencePart.OWN_FLOWS),
        round_traffic=stored.size(EvidencePart.ROUND_TRAFFIC),
        heads_size=stored.size(EvidencePart.HEADS_SIZE),
        trees_size=stored.size(EvidencePart.TREES_SIZE),
    )


@step
def tree_evidence(unit: WorkUnit, draw: SiteDraw) -> SharedEvidence:
    arrays = reuse_arrays(
        CachedStage.EVIDENCE,
        _tree_evidence_inputs(unit, draw.sample),
        lambda: _pack_grown(gather_tree_evidence(draw, unit.layout.seed)),
    )
    stored = _Archive(arrays, SiteCount(len(draw.federation.peers)))
    return SharedEvidence(
        labeled=stored.grown(EvidencePart.LABELED),
        unlabeled=stored.grown(EvidencePart.UNLABELED),
        test=stored.grown(EvidencePart.TEST),
        own_flows=stored.each_peer(EvidencePart.OWN_FLOWS, EvidencePart.PEER_TREES),
        round_traffic=stored.size(EvidencePart.ROUND_TRAFFIC),
        peer_model_size=stored.size(EvidencePart.TREES_SIZE),
    )


class EvidenceRecipe(FrozenRecord):
    layout: SiteLayout
    source: EvidenceSource
    change: TrainingChange | None
    share: Share
    attack: AttackPlan | None


def evidence_recipe(unit: WorkUnit) -> EvidenceRecipe:
    return EvidenceRecipe(
        layout=unit.layout,
        source=evidence_source(unit.method),
        change=training_change(unit.method),
        share=peer_tree_share(unit.method),
        attack=unit.trained_attack(),
    )


class PeerEvidence:
    def __init__(self, draw: SiteDraw) -> None:
        self.draw: SiteDraw = draw
        self.recipe: EvidenceRecipe | None = None
        self.base: SharedEvidence | None = None
        self.attack: AttackPlan | None = None
        self.answers: SharedEvidence | None = None

    def get(self, unit: WorkUnit) -> SharedEvidence:
        recipe = evidence_recipe(unit)
        if self.base is None or self.recipe != recipe:
            self.base = (
                tree_evidence(unit, self.draw)
                if recipe.source is EvidenceSource.TREES
                else blend_evidence(gathered_evidence(unit, self.draw), recipe.share)
            )
            self.recipe = recipe
            self.answers = None
        if unit.attack is None or not unit.attack.is_answer_rule():
            return self.base
        if self.answers is None or self.attack != unit.attack:
            self.answers = bend_answers(self.base, self.draw, unit.attack, unit.layout.seed)
            self.attack = unit.attack
        return self.answers


@step
def shared_evidence(
    unit: WorkUnit, draw: SiteDraw, store: PeerEvidence | None = None
) -> SharedEvidence:
    active = store if store is not None and store.draw is draw else PeerEvidence(draw)
    return active.get(unit)
