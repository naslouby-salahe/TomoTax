from collections.abc import Mapping

import numpy as np

from tomotax.attacks.answers import bend_answers
from tomotax.attacks.plans import AttackPlan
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
from tomotax.experiment.units import WorkUnit, is_tree_only_method, peer_tree_share, training_change
from tomotax.federation.peers import blend_evidence, gather_evidence, gather_tree_evidence
from tomotax.learning.probe import (
    FlowEvidence,
    GatheredEvidence,
    GatheredFlows,
    OwnOpinions,
    PeerAnswers,
    SharedEvidence,
)
from tomotax.runtime.logs import step
from tomotax.runtime.provenance import attack_digest, training_digest
from tomotax.runtime.reuse import reuse_arrays
from tomotax.types import (
    ArrayName,
    Attack,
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


class EvidenceInputs(FrozenRecord):
    layout: SiteLayout
    change: TrainingChange | None
    condition: SiteCondition
    sample: SampleIdentity
    code: FileDigest
    device: TorchDevice
    tree_threads: ThreadCount
    dataset: DatasetSettings | DeviceDatasetSettings
    seeds: tuple[Seed, ...]
    sites: SiteSettings
    representation: RepresentationSettings
    aggregation: AggregationSettings
    trees: TreeSettings
    local_trees: TreeSettings
    probe: ProbeSettings
    poisoning: PoisoningInputs | None


def _evidence_inputs(
    unit: WorkUnit, attack: AttackPlan | None, sample: SampleIdentity
) -> EvidenceInputs:
    layout = unit.layout
    settings = study_config()
    poisoning = None
    if attack is not None:
        poisoning = PoisoningInputs(plan=attack, code=attack_digest(), settings=settings.poisoning)
    return EvidenceInputs(
        layout=layout,
        change=training_change(unit.method),
        condition=site_condition(layout.dataset, layout.condition),
        sample=sample,
        code=training_digest(),
        device=runtime_settings().device,
        tree_threads=runtime_settings().cpu_threads,
        dataset=settings.datasets[layout.dataset],
        seeds=settings.experiments.chosen_seeds(),
        sites=settings.sites,
        representation=settings.representation,
        aggregation=settings.aggregation,
        trees=settings.trees[TreeRole.PEER],
        local_trees=settings.trees[TreeRole.LOCAL],
        probe=settings.probe,
        poisoning=poisoning,
    )


def _name(flows: EvidencePart, part: EvidencePart, index: SiteCount | None = None) -> ArrayName:
    return ArrayName(f"{flows}_{part}" if index is None else f"{flows}_{part}_{index}")


def _pack_answers(
    arrays: dict[ArrayName, StoredArray], flows: EvidencePart, answers: tuple[PeerAnswers, ...]
) -> None:
    for index, found in enumerate(answers, start=1):
        arrays[_name(flows, EvidencePart.PEER_HEAD, SiteCount(index))] = found.heads
        arrays[_name(flows, EvidencePart.PEER_TREES, SiteCount(index))] = found.trees


def _pack(evidence: GatheredEvidence) -> dict[ArrayName, StoredArray]:
    arrays: dict[ArrayName, StoredArray] = {
        ArrayName(EvidencePart.ROUND_TRAFFIC): np.array([evidence.round_traffic]),
        ArrayName(EvidencePart.HEADS_SIZE): np.array([evidence.heads_size]),
        ArrayName(EvidencePart.TREES_SIZE): np.array([evidence.trees_size]),
    }
    for flows, found in (
        (EvidencePart.LABELED, evidence.labeled),
        (EvidencePart.UNLABELED, evidence.unlabeled),
        (EvidencePart.TEST, evidence.test),
    ):
        arrays[_name(flows, EvidencePart.EMBEDDINGS)] = found.embeddings
        arrays[_name(flows, EvidencePart.PROBED)] = found.own.probed
        arrays[_name(flows, EvidencePart.GROWN)] = found.own.grown
        _pack_answers(arrays, flows, found.peers)
    _pack_answers(arrays, EvidencePart.OWN_FLOWS, evidence.own_flows)
    return arrays


def _unpack_answers(
    arrays: Mapping[ArrayName, StoredArray], flows: EvidencePart, peers: SiteCount
) -> tuple[PeerAnswers, ...]:
    def read(part: EvidencePart, index: SiteCount) -> Probabilities:
        return np.asarray(arrays[_name(flows, part, index)], dtype=np.float64)

    numbers = [SiteCount(index + 1) for index in range(peers)]
    return tuple(
        PeerAnswers(
            read(EvidencePart.PEER_HEAD, number),
            read(EvidencePart.PEER_TREES, number),
        )
        for number in numbers
    )


def _unpack(
    arrays: Mapping[ArrayName, StoredArray], flows: EvidencePart, peers: SiteCount
) -> GatheredFlows:
    def read(part: EvidencePart) -> Probabilities:
        return np.asarray(arrays[_name(flows, part)], dtype=np.float64)

    return GatheredFlows(
        embeddings=read(EvidencePart.EMBEDDINGS),
        own=OwnOpinions(read(EvidencePart.PROBED), read(EvidencePart.GROWN)),
        peers=_unpack_answers(arrays, flows, peers),
    )


def _size(arrays: Mapping[ArrayName, StoredArray], part: EvidencePart) -> Kibibytes:
    return Kibibytes(np.sum(np.asarray(arrays[ArrayName(part)], dtype=np.float64)))


@step
def gathered_evidence(unit: WorkUnit, draw: SiteDraw) -> GatheredEvidence:
    bends_answers = unit.attack is not None and unit.attack.is_answer_rule()
    trained = None if bends_answers else unit.attack
    change = training_change(unit.method)
    arrays = reuse_arrays(
        CachedStage.EVIDENCE,
        _evidence_inputs(unit, trained, draw.sample),
        lambda: _pack(gather_evidence(draw, unit.layout.seed, trained, change)),
    )
    peers = SiteCount(len(draw.federation.peers))
    return GatheredEvidence(
        labeled=_unpack(arrays, EvidencePart.LABELED, peers),
        unlabeled=_unpack(arrays, EvidencePart.UNLABELED, peers),
        test=_unpack(arrays, EvidencePart.TEST, peers),
        own_flows=_unpack_answers(arrays, EvidencePart.OWN_FLOWS, peers),
        round_traffic=_size(arrays, EvidencePart.ROUND_TRAFFIC),
        heads_size=_size(arrays, EvidencePart.HEADS_SIZE),
        trees_size=_size(arrays, EvidencePart.TREES_SIZE),
    )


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


def _tree_evidence_inputs(
    unit: WorkUnit, attack: AttackPlan | None, sample: SampleIdentity
) -> TreeEvidenceInputs:
    layout = unit.layout
    settings = study_config()
    poisoning = None
    if attack is not None:
        poisoning = PoisoningInputs(plan=attack, code=attack_digest(), settings=settings.poisoning)
    return TreeEvidenceInputs(
        layout=layout,
        condition=site_condition(layout.dataset, layout.condition),
        sample=sample,
        code=training_digest(),
        tree_threads=runtime_settings().cpu_threads,
        dataset=settings.datasets[layout.dataset],
        seeds=settings.experiments.chosen_seeds(),
        sites=settings.sites,
        most_folds=settings.probe.most_folds,
        trees=settings.trees[TreeRole.PEER],
        local_trees=settings.trees[TreeRole.LOCAL],
        poisoning=poisoning,
    )


def _pack_tree_evidence(evidence: SharedEvidence) -> dict[ArrayName, StoredArray]:
    arrays: dict[ArrayName, StoredArray] = {
        ArrayName(EvidencePart.ROUND_TRAFFIC): np.array([evidence.round_traffic]),
        ArrayName(EvidencePart.TREES_SIZE): np.array([evidence.peer_model_size]),
    }
    for flows, found in (
        (EvidencePart.LABELED, evidence.labeled),
        (EvidencePart.UNLABELED, evidence.unlabeled),
        (EvidencePart.TEST, evidence.test),
    ):
        arrays[_name(flows, EvidencePart.GROWN)] = found.own.grown
        for index, answers in enumerate(found.peers, start=1):
            arrays[_name(flows, EvidencePart.PEER_TREES, SiteCount(index))] = answers
    for index, answers in enumerate(evidence.own_flows, start=1):
        arrays[_name(EvidencePart.OWN_FLOWS, EvidencePart.PEER_TREES, SiteCount(index))] = answers
    return arrays


def _unpack_tree_flow(
    arrays: Mapping[ArrayName, StoredArray], flows: EvidencePart, peers: SiteCount
) -> FlowEvidence:
    grown = np.asarray(arrays[_name(flows, EvidencePart.GROWN)], dtype=np.float64)
    numbers = [SiteCount(index + 1) for index in range(peers)]
    return FlowEvidence(
        embeddings=np.empty((len(grown), 0), dtype=np.float64),
        own=OwnOpinions(grown, grown),
        peers=tuple(
            np.asarray(arrays[_name(flows, EvidencePart.PEER_TREES, number)], dtype=np.float64)
            for number in numbers
        ),
    )


@step
def tree_evidence(unit: WorkUnit, draw: SiteDraw) -> SharedEvidence:
    ignores_attack = unit.attack is not None and (
        unit.attack.is_answer_rule() or unit.attack.kind is Attack.REVERSED_UPDATES
    )
    trained = None if ignores_attack else unit.attack
    arrays = reuse_arrays(
        CachedStage.EVIDENCE,
        _tree_evidence_inputs(unit, trained, draw.sample),
        lambda: _pack_tree_evidence(gather_tree_evidence(draw, unit.layout.seed)),
    )
    peers = SiteCount(len(draw.federation.peers))
    numbers = [SiteCount(index + 1) for index in range(peers)]
    return SharedEvidence(
        labeled=_unpack_tree_flow(arrays, EvidencePart.LABELED, peers),
        unlabeled=_unpack_tree_flow(arrays, EvidencePart.UNLABELED, peers),
        test=_unpack_tree_flow(arrays, EvidencePart.TEST, peers),
        own_flows=tuple(
            np.asarray(
                arrays[_name(EvidencePart.OWN_FLOWS, EvidencePart.PEER_TREES, number)],
                dtype=np.float64,
            )
            for number in numbers
        ),
        round_traffic=_size(arrays, EvidencePart.ROUND_TRAFFIC),
        peer_model_size=_size(arrays, EvidencePart.TREES_SIZE),
    )


class EvidenceRecipe(FrozenRecord):
    layout: SiteLayout
    source: EvidenceSource
    change: TrainingChange | None
    share: Share
    attack: AttackPlan | None


def evidence_recipe(unit: WorkUnit) -> EvidenceRecipe:
    trees = is_tree_only_method(unit.method)
    attack = unit.attack
    if attack and (attack.is_answer_rule() or (trees and attack.kind is Attack.REVERSED_UPDATES)):
        attack = None
    return EvidenceRecipe(
        layout=unit.layout,
        source=EvidenceSource.TREES if trees else EvidenceSource.SHARED,
        change=training_change(unit.method),
        share=peer_tree_share(unit.method),
        attack=attack,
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
