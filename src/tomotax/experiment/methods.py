from dataclasses import dataclass

from tomotax.baselines.local import train_local_network, train_local_trees
from tomotax.baselines.stacking import stack_peers
from tomotax.datasets.sites import SiteDraw, SiteLayout
from tomotax.experiment.evidence import shared_evidence
from tomotax.learning.probe import EmbeddedLabels, LabeledEvidence, fit_probe
from tomotax.runtime.logs import step
from tomotax.types import ClassCount, FrozenRecord, Kibibytes, Method, Probabilities


class WorkUnit(FrozenRecord):
    layout: SiteLayout
    method: Method


@dataclass(frozen=True, slots=True)
class Prediction:
    probabilities: Probabilities
    exchanged: Kibibytes


def _predict_with_peers(unit: WorkUnit, draw: SiteDraw) -> Prediction:
    evidence = shared_evidence(unit.layout, draw)
    recipient = draw.federation.recipient
    count = ClassCount(len(draw.federation.classes))
    if unit.method is Method.STACKING:
        labeled = LabeledEvidence(evidence.labeled, recipient.classes, count)
        exchanged = Kibibytes(evidence.round_traffic + evidence.peer_model_size)
        return Prediction(stack_peers(labeled, evidence.test), exchanged)
    embedded = EmbeddedLabels(evidence.labeled.embeddings, recipient.classes, count)
    found = fit_probe(embedded).predict(evidence.test.embeddings)
    return Prediction(found, evidence.round_traffic)


@step
def predict_test_flows(unit: WorkUnit, draw: SiteDraw) -> Prediction:
    recipient, flows = draw.federation.recipient, draw.test.flows
    classes, seed = ClassCount(len(draw.federation.classes)), unit.layout.seed
    match unit.method:
        case Method.LOCAL_NETWORK:
            found = train_local_network(recipient, classes, seed).predict(flows)
        case Method.LOCAL_TREES:
            found = train_local_trees(recipient, classes, seed).predict(flows)
        case Method.SHARED_REPRESENTATION | Method.STACKING:
            return _predict_with_peers(unit, draw)
    return Prediction(found, Kibibytes(0))
