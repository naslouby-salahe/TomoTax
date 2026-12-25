from collections.abc import Sequence

from tomotax.attacks.plans import AttackPlan
from tomotax.attacks.poisoning import poison_sites
from tomotax.config import StudyConfig, runtime_settings, study_config
from tomotax.datasets.prepare import current_inputs, prepare_dataset
from tomotax.datasets.sites import SiteLayout, draw_sites
from tomotax.evaluation.metrics import ClassRoles, measure_detection
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.experiment.methods import predict_test_flows
from tomotax.experiment.units import WorkUnit
from tomotax.runtime.logs import emit, stage, step
from tomotax.runtime.parallel import run_in_processes
from tomotax.runtime.provenance import program_digest
from tomotax.runtime.reuse import reuse
from tomotax.types import (
    CachedStage,
    FileDigest,
    FrozenRecord,
    LogEvent,
    LogField,
    LogLevel,
    OperationName,
    Study,
    ThreadCount,
    TorchDevice,
)


class UnitInputs(FrozenRecord):
    unit: WorkUnit
    data: FileDigest
    code: FileDigest
    settings: StudyConfig
    device: TorchDevice
    tree_threads: ThreadCount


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
        tree_threads=runtime_settings().cpu_threads,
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


class SharedTraining(FrozenRecord):
    layout: SiteLayout
    attack: AttackPlan | None


def _shared_training(unit: WorkUnit) -> SharedTraining:
    changes_answers_only = unit.attack is not None and unit.attack.is_answer_rule()
    return SharedTraining(layout=unit.layout, attack=None if changes_answers_only else unit.attack)


def complete_group(units: tuple[WorkUnit, ...]) -> tuple[RunOutcome, ...]:
    return tuple(map(complete_unit, units))


@stage
def complete_units(units: Sequence[WorkUnit], study: Study) -> tuple[RunOutcome, ...]:
    for dataset in dict.fromkeys(unit.layout.dataset for unit in units):
        _ = prepare_dataset(dataset)
    groups: dict[SharedTraining, list[WorkUnit]] = {}
    for unit in units:
        groups.setdefault(_shared_training(unit), []).append(unit)
    members = tuple(map(tuple, groups.values()))
    finished = run_in_processes(complete_group, members, OperationName(study))
    outcomes = {
        unit: outcome
        for group, found in zip(members, finished, strict=True)
        for unit, outcome in zip(group, found, strict=True)
    }
    return tuple(outcomes[unit] for unit in units)
