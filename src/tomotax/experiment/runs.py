from collections.abc import Sequence

from tomotax.attacks.plans import AttackPlan
from tomotax.attacks.poisoning import poison_sites
from tomotax.config import StudyConfig, runtime_settings, study_config
from tomotax.datasets.prepare import current_inputs, prepare_dataset
from tomotax.datasets.sites import SiteLayout, draw_sites
from tomotax.evaluation.metrics import ClassRoles, collect_evidence, measure_detection
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.experiment.methods import PredictionBatch, pooling_traffic, predict_test_flows
from tomotax.experiment.units import WorkUnit, is_tree_only_method
from tomotax.runtime.logs import emit, stage, step
from tomotax.runtime.parallel import run_in_processes
from tomotax.runtime.provenance import program_digest
from tomotax.runtime.reuse import prune_cached_arrays, reuse
from tomotax.types import (
    Attack,
    CachedStage,
    DataIntegrityError,
    EvidenceSource,
    FileDigest,
    FrozenRecord,
    LogEvent,
    LogField,
    LogLevel,
    Method,
    OperationName,
    Study,
    ThreadCount,
    TorchDevice,
)


class SharedTraining(FrozenRecord):
    layout: SiteLayout
    attack: AttackPlan | None


class DrawKey(SharedTraining):
    data: FileDigest


class UnitInputs(FrozenRecord):
    unit: WorkUnit
    data: FileDigest
    code: FileDigest
    settings: StudyConfig
    device: TorchDevice
    tree_threads: ThreadCount


def _prepare_draw(
    inputs: UnitInputs, cached_draws: dict[DrawKey, PredictionBatch]
) -> PredictionBatch:
    unit = inputs.unit
    key = DrawKey(layout=unit.layout, attack=_trained_attack(unit), data=inputs.data)
    found = cached_draws.get(key)
    if found is None:
        base = draw_sites(unit.layout)
        if base.sample.data != inputs.data:
            raise DataIntegrityError(f"Input change before training {unit.layout}")
        found = PredictionBatch(
            base if key.attack is None else poison_sites(base, key.attack, unit.layout.seed)
        )
        cached_draws[key] = found
    return found


def _trained_attack(unit: WorkUnit) -> AttackPlan | None:
    if unit.attack is None or unit.attack.is_answer_rule():
        return None
    if is_tree_only_method(unit.method) and unit.attack.kind is Attack.REVERSED_UPDATES:
        return None
    return unit.attack


@stage
def compute_unit(unit: WorkUnit, batch: PredictionBatch) -> RunOutcome:
    draw = batch.draw
    roles = ClassRoles(draw.federation.benign, draw.federation.critical)
    prediction = predict_test_flows(unit, draw, batch.peers)
    evidence = collect_evidence(
        prediction.probabilities, draw.test.classes, roles, draw.federation.classes
    )
    return RunOutcome(
        sample=draw.sample,
        dataset=unit.layout.dataset,
        labels=unit.layout.labels,
        condition=unit.condition(),
        seed=unit.layout.seed,
        method=unit.method,
        evidence=evidence,
        detection=measure_detection(evidence),
        exchanged=prediction.exchanged,
        scaling=draw.scaling,
        pooling=pooling_traffic(draw, unit.method),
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


def _complete_with_draws(
    unit: WorkUnit, cached_draws: dict[DrawKey, PredictionBatch]
) -> RunOutcome:
    inputs = unit_inputs(unit)
    outcome = reuse(
        CachedStage.OUTCOMES,
        inputs,
        RunOutcome,
        lambda: compute_unit(unit, _prepare_draw(inputs, cached_draws)),
    )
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


class GroupKey(FrozenRecord):
    training: SharedTraining
    source: EvidenceSource
    standalone: Method | None


def _shared_training(unit: WorkUnit) -> GroupKey:
    standalone_methods = {
        Method.LOCAL_NETWORK,
        Method.LOCAL_TREES,
        Method.CENTRALIZED_NETWORK,
        Method.CENTRALIZED_TREES,
        Method.FEDMT,
    }
    standalone = unit.method if unit.method in standalone_methods else None
    training = SharedTraining(layout=unit.layout, attack=_trained_attack(unit))
    source = EvidenceSource.TREES if is_tree_only_method(unit.method) else EvidenceSource.SHARED
    return GroupKey(training=training, source=source, standalone=standalone)


def complete_group(units: tuple[WorkUnit, ...]) -> tuple[RunOutcome, ...]:
    cached_draws: dict[DrawKey, PredictionBatch] = {}
    return tuple(_complete_with_draws(unit, cached_draws) for unit in units)


@stage
def complete_units(units: Sequence[WorkUnit], study: Study) -> tuple[RunOutcome, ...]:
    prune_cached_arrays()
    for dataset in dict.fromkeys(unit.layout.dataset for unit in units):
        _ = prepare_dataset(dataset)
    groups: dict[GroupKey, list[WorkUnit]] = {}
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
