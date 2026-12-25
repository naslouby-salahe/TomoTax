from tomotax.attacks.poisoning import poison_sites
from tomotax.config import StudyConfig, runtime_settings, study_config
from tomotax.datasets.prepare import current_inputs
from tomotax.datasets.sites import draw_sites
from tomotax.evaluation.metrics import ClassRoles, measure_detection
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.experiment.methods import predict_test_flows
from tomotax.experiment.peer_methods import WorkUnit
from tomotax.runtime.logs import emit, stage, step
from tomotax.runtime.provenance import program_digest
from tomotax.runtime.reuse import reuse
from tomotax.types import (
    CachedStage,
    FileDigest,
    FrozenRecord,
    LogEvent,
    LogField,
    LogLevel,
    TorchDevice,
)


class UnitInputs(FrozenRecord):
    unit: WorkUnit
    data: FileDigest
    code: FileDigest
    settings: StudyConfig
    device: TorchDevice


@stage
def compute_unit(unit: WorkUnit) -> RunOutcome:
    draw = draw_sites(unit.layout)
    if unit.attack is not None:
        draw = poison_sites(draw, unit.attack, unit.layout.seed)
    roles = ClassRoles(draw.federation.benign, draw.federation.critical)
    prediction = predict_test_flows(unit, draw)
    quality = measure_detection(prediction.probabilities, draw.test.classes, roles)
    return RunOutcome(
        dataset=unit.layout.dataset,
        labels=unit.layout.labels,
        condition=unit.condition(),
        seed=unit.layout.seed,
        method=unit.method,
        detection=quality,
        exchanged=prediction.exchanged,
    )


@step
def unit_inputs(unit: WorkUnit) -> UnitInputs:
    return UnitInputs(
        unit=unit,
        data=current_inputs(unit.layout.dataset),
        code=program_digest(),
        settings=study_config(),
        device=runtime_settings().device,
    )


@stage
def complete_unit(unit: WorkUnit) -> RunOutcome:
    outcome = reuse(CachedStage.OUTCOMES, unit_inputs(unit), RunOutcome, lambda: compute_unit(unit))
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
