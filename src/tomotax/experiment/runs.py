from dataclasses import dataclass

from tomotax.baselines.local import train_local_network, train_local_trees
from tomotax.config import StudyConfig, runtime_settings, study_config
from tomotax.datasets.prepare import current_inputs
from tomotax.datasets.sites import SiteDraw, SiteLayout, draw_sites
from tomotax.evaluation.metrics import ClassRoles, measure_detection
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.federation.communication import round_traffic
from tomotax.federation.rounds import train_shared_model
from tomotax.learning.probe import EmbeddedLabels, fit_probe
from tomotax.paths import every_source_file
from tomotax.runtime.logs import emit, stage, step
from tomotax.runtime.reuse import reuse
from tomotax.runtime.storage import sources_fingerprint
from tomotax.types import (
    CachedStage,
    ClassCount,
    FileDigest,
    FrozenRecord,
    Kibibytes,
    LogEvent,
    LogField,
    LogLevel,
    Method,
    Probabilities,
    TorchDevice,
)


class WorkUnit(FrozenRecord):
    layout: SiteLayout
    method: Method


class UnitInputs(FrozenRecord):
    unit: WorkUnit
    data: FileDigest
    code: FileDigest
    settings: StudyConfig
    device: TorchDevice


@dataclass(frozen=True, slots=True)
class Prediction:
    probabilities: Probabilities
    exchanged: Kibibytes


def _predict_from_embeddings(unit: WorkUnit, draw: SiteDraw) -> Prediction:
    recipient = draw.federation.recipient
    model = train_shared_model(draw.federation, unit.layout.seed)
    classes = ClassCount(len(draw.federation.classes))
    labeled = EmbeddedLabels(model.embed(recipient.labeled), recipient.classes, classes)
    probabilities = fit_probe(labeled).predict(model.embed(draw.test.flows))
    return Prediction(probabilities, round_traffic(model))


@step
def predict_test_flows(unit: WorkUnit, draw: SiteDraw) -> Prediction:
    recipient, flows = draw.federation.recipient, draw.test.flows
    classes, seed = ClassCount(len(draw.federation.classes)), unit.layout.seed
    match unit.method:
        case Method.SHARED_REPRESENTATION:
            return _predict_from_embeddings(unit, draw)
        case Method.LOCAL_NETWORK:
            found = train_local_network(recipient, classes, seed).predict(flows)
        case Method.LOCAL_TREES:
            found = train_local_trees(recipient, classes, seed).predict(flows)
    return Prediction(found, Kibibytes(0))


@stage
def compute_unit(unit: WorkUnit) -> RunOutcome:
    draw = draw_sites(unit.layout)
    roles = ClassRoles(draw.federation.benign, draw.federation.critical)
    prediction = predict_test_flows(unit, draw)
    quality = measure_detection(prediction.probabilities, draw.test.classes, roles)
    return RunOutcome(
        dataset=unit.layout.dataset,
        labels=unit.layout.labels,
        seed=unit.layout.seed,
        method=unit.method,
        detection=quality,
        exchanged=prediction.exchanged,
    )


@stage
def complete_unit(unit: WorkUnit) -> RunOutcome:
    inputs = UnitInputs(
        unit=unit,
        data=current_inputs(unit.layout.dataset),
        code=sources_fingerprint(every_source_file()),
        settings=study_config(),
        device=runtime_settings().device,
    )
    outcome = reuse(CachedStage.OUTCOMES, inputs, RunOutcome, lambda: compute_unit(unit))
    emit(
        LogLevel.INFO,
        LogEvent.METHOD_MEASURED,
        {
            LogField.DATASET: outcome.dataset,
            LogField.LABELS: outcome.labels,
            LogField.SEED: outcome.seed,
            LogField.METHOD: outcome.method,
            LogField.MACRO_F1: outcome.detection.macro_f1,
        },
    )
    return outcome
