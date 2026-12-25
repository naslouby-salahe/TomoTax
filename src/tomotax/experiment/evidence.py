from collections.abc import Mapping

import numpy as np

from tomotax.config import (
    AggregationSettings,
    DatasetSettings,
    PeerModelSettings,
    RepresentationSettings,
    SiteSettings,
    TreeSettings,
    runtime_settings,
    study_config,
)
from tomotax.datasets.prepare import current_inputs
from tomotax.datasets.sites import SiteDraw, SiteLayout
from tomotax.federation.peers import gather_evidence
from tomotax.learning.probe import FlowEvidence, SharedEvidence
from tomotax.paths import training_source_files
from tomotax.runtime.logs import step
from tomotax.runtime.reuse import reuse_arrays
from tomotax.runtime.storage import sources_fingerprint
from tomotax.types import (
    ArrayName,
    CachedStage,
    EvidencePart,
    FileDigest,
    FrozenRecord,
    Kibibytes,
    SiteCount,
    StoredArray,
    TorchDevice,
    TreeRole,
)


class EvidenceInputs(FrozenRecord):
    layout: SiteLayout
    data: FileDigest
    code: FileDigest
    device: TorchDevice
    dataset: DatasetSettings
    sites: SiteSettings
    representation: RepresentationSettings
    aggregation: AggregationSettings
    trees: TreeSettings
    peer_models: PeerModelSettings


def _evidence_inputs(layout: SiteLayout) -> EvidenceInputs:
    settings = study_config()
    return EvidenceInputs(
        layout=layout,
        data=current_inputs(layout.dataset),
        code=sources_fingerprint(training_source_files()),
        device=runtime_settings().device,
        dataset=settings.datasets[layout.dataset],
        sites=settings.sites,
        representation=settings.representation,
        aggregation=settings.aggregation,
        trees=settings.trees[TreeRole.PEER],
        peer_models=settings.peer_models,
    )


def _name(flows: EvidencePart, part: EvidencePart, index: SiteCount | None = None) -> ArrayName:
    return ArrayName(f"{flows}_{part}" if index is None else f"{flows}_{part}_{index}")


def _pack(evidence: SharedEvidence) -> dict[ArrayName, StoredArray]:
    arrays: dict[ArrayName, StoredArray] = {
        ArrayName(EvidencePart.ROUND_TRAFFIC): np.array([evidence.round_traffic]),
        ArrayName(EvidencePart.PEER_MODEL_SIZE): np.array([evidence.peer_model_size]),
    }
    for flows, found in (
        (EvidencePart.LABELED, evidence.labeled),
        (EvidencePart.UNLABELED, evidence.unlabeled),
        (EvidencePart.TEST, evidence.test),
    ):
        arrays[_name(flows, EvidencePart.EMBEDDINGS)] = found.embeddings
        for index, scores in enumerate(found.peers, start=1):
            arrays[_name(flows, EvidencePart.PEER, SiteCount(index))] = scores
    return arrays


def _unpack(
    arrays: Mapping[ArrayName, StoredArray], flows: EvidencePart, peers: SiteCount
) -> FlowEvidence:
    names = [_name(flows, EvidencePart.PEER, SiteCount(index + 1)) for index in range(peers)]
    return FlowEvidence(
        embeddings=np.asarray(arrays[_name(flows, EvidencePart.EMBEDDINGS)], dtype=np.float64),
        peers=tuple(np.asarray(arrays[name], dtype=np.float64) for name in names),
    )


def _size(arrays: Mapping[ArrayName, StoredArray], part: EvidencePart) -> Kibibytes:
    return Kibibytes(np.sum(np.asarray(arrays[ArrayName(part)], dtype=np.float64)))


@step
def shared_evidence(layout: SiteLayout, draw: SiteDraw) -> SharedEvidence:
    arrays = reuse_arrays(
        CachedStage.EVIDENCE,
        _evidence_inputs(layout),
        lambda: _pack(gather_evidence(draw, layout.seed)),
    )
    peers = SiteCount(len(draw.federation.peers))
    return SharedEvidence(
        labeled=_unpack(arrays, EvidencePart.LABELED, peers),
        unlabeled=_unpack(arrays, EvidencePart.UNLABELED, peers),
        test=_unpack(arrays, EvidencePart.TEST, peers),
        round_traffic=_size(arrays, EvidencePart.ROUND_TRAFFIC),
        peer_model_size=_size(arrays, EvidencePart.PEER_MODEL_SIZE),
    )
