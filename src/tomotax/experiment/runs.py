from tomotax.baselines.local import train_local_network, train_local_trees
from tomotax.config import StudyConfig, runtime_settings, study_config
from tomotax.datasets.prepare import current_inputs
from tomotax.datasets.sites import SiteDraw, SiteLayout, draw_sites
from tomotax.evaluation.metrics import ClassRoles, measure_detection
from tomotax.evaluation.outcomes import RunOutcome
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


@step
def predict_test_flows(unit: WorkUnit, draw: SiteDraw) -> Probabilities:
    federation = draw.federation
    classes = ClassCount(len(federation.classes))
    match unit.method:
        case Method.LOCAL_NETWORK:
            model = train_local_network(federation.recipient, classes, unit.layout.seed)
        case Method.LOCAL_TREES:
            model = train_local_trees(federation.recipient, classes, unit.layout.seed)
    return model.predict(draw.test.flows)


@stage
def compute_unit(unit: WorkUnit) -> RunOutcome:
    draw = draw_sites(unit.layout)
    roles = ClassRoles(draw.federation.benign, draw.federation.critical)
    quality = measure_detection(predict_test_flows(unit, draw), draw.test.classes, roles)
    return RunOutcome(
        dataset=unit.layout.dataset,
        labels=unit.layout.labels,
        seed=unit.layout.seed,
        method=unit.method,
        detection=quality,
        exchanged=Kibibytes(0),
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
