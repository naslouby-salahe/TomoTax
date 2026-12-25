from dataclasses import dataclass

from tomotax.baselines.local import train_local_network, train_local_trees
from tomotax.baselines.stacking import stack_peers
from tomotax.datasets.sites import SiteDraw, SiteLayout
from tomotax.experiment.evidence import shared_evidence
from tomotax.learning.local_prior import OwnLabels, fit_local_prior
from tomotax.learning.probe import EmbeddedLabels, LabeledEvidence, SharedEvidence, fit_probe
from tomotax.learning.student import distill
from tomotax.runtime.logs import step
from tomotax.types import ClassCount, FrozenRecord, Kibibytes, Method, Probabilities


class WorkUnit(FrozenRecord):
    layout: SiteLayout
    method: Method


@dataclass(frozen=True, slots=True)
class Prediction:
    probabilities: Probabilities
    exchanged: Kibibytes


def _predict_from_representation(
    unit: WorkUnit, draw: SiteDraw, evidence: SharedEvidence
) -> Probabilities:
    recipient = draw.federation.recipient
    count = ClassCount(len(draw.federation.classes))
    embedded = EmbeddedLabels(evidence.labeled.embeddings, recipient.classes, count)
    if unit.method is Method.SHARED_REPRESENTATION:
        return fit_probe(embedded).predict(evidence.test.embeddings)
    seed = unit.layout.seed
    prior = fit_local_prior(OwnLabels(recipient.labeled, embedded), seed)
    targets = prior.predict(recipient.unlabeled, evidence.unlabeled.embeddings)
    return distill(recipient, targets, seed).predict(draw.test.flows)


def _predict_by_stacking(unit: WorkUnit, draw: SiteDraw, evidence: SharedEvidence) -> Probabilities:
    recipient = draw.federation.recipient
    count = ClassCount(len(draw.federation.classes))
    labeled = LabeledEvidence(evidence.labeled, recipient.classes, count)
    if unit.method is Method.STACKING:
        return stack_peers(labeled, evidence.test)
    targets = stack_peers(labeled, evidence.unlabeled)
    return distill(recipient, targets, unit.layout.seed).predict(draw.test.flows)


def _predict_with_peers(unit: WorkUnit, draw: SiteDraw) -> Prediction:
    evidence = shared_evidence(unit.layout, draw)
    if unit.method in {Method.SHARED_REPRESENTATION, Method.SELF_DISTILLATION}:
        found = _predict_from_representation(unit, draw, evidence)
        return Prediction(found, evidence.round_traffic)
    exchanged = Kibibytes(evidence.round_traffic + evidence.peer_model_size)
    return Prediction(_predict_by_stacking(unit, draw, evidence), exchanged)


@step
def predict_test_flows(unit: WorkUnit, draw: SiteDraw) -> Prediction:
    recipient, flows = draw.federation.recipient, draw.test.flows
    classes, seed = ClassCount(len(draw.federation.classes)), unit.layout.seed
    match unit.method:
        case Method.LOCAL_NETWORK:
            found = train_local_network(recipient, classes, seed).predict(flows)
        case Method.LOCAL_TREES:
            found = train_local_trees(recipient, classes, seed).predict(flows)
        case _:
            return _predict_with_peers(unit, draw)
    return Prediction(found, Kibibytes(0))
