import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from itertools import product
from operator import itemgetter

import numpy as np

from tomotax.config import study_config
from tomotax.evaluation.metrics import DetectionEvidence, class_f1
from tomotax.evaluation.outcomes import RunOutcome, attacked_cohort, measured
from tomotax.runtime.logs import step
from tomotax.types import (
    CellCount,
    ClassName,
    ClassRole,
    Condition,
    ConditionName,
    CostFinding,
    DataIntegrityError,
    Dataset,
    FamilySize,
    Finding,
    FlowCount,
    GroupCount,
    ItemCount,
    LabelCount,
    MeanRank,
    Measure,
    Measurement,
    MeasureVector,
    Method,
    Probability,
    ResampleCount,
    ResampleWeights,
    Seed,
    SeedCount,
    SeedValues,
    Share,
    SignMatrix,
    Spread,
)


@dataclass(frozen=True, slots=True)
class Cell:
    dataset: Dataset
    labels: LabelCount


@dataclass(frozen=True, slots=True)
class Treatment:
    method: Method
    condition: ConditionName


@dataclass(frozen=True, slots=True)
class Contrast:
    reference: Treatment
    comparator: Treatment


@dataclass(frozen=True, slots=True)
class Interval:
    lower: Measurement
    upper: Measurement


@dataclass(frozen=True, slots=True)
class CellSummary:
    cell: Cell
    treatment: Treatment
    measure: Measure
    seeds: SeedCount
    mean: Measurement
    deviation: Spread | None
    interval: Interval | None
    rank: MeanRank


@dataclass(frozen=True, slots=True)
class TreatmentOverview:
    treatment: Treatment
    cells: CellCount
    means: Mapping[Measure, Measurement]
    rank: MeanRank


@dataclass(frozen=True, slots=True)
class CellDifference:
    cell: Cell
    contrast: Contrast
    measure: Measure
    seeds: SeedCount
    reference_mean: Measurement
    comparator_mean: Measurement
    difference: Measurement
    interval: Interval | None
    better: SeedCount
    worse: SeedCount


@dataclass(frozen=True, slots=True)
class Comparison:
    leave_one_out: Interval | None
    blocks: GroupCount
    contrast: Contrast
    measure: Measure
    cells: CellCount
    reference_mean: Measurement
    comparator_mean: Measurement
    difference: Measurement
    better: CellCount
    worse: CellCount
    sign_flip: Probability
    signed_rank: Probability
    adjusted_sign_flip: Probability
    adjusted_signed_rank: Probability
    family: FamilySize
    smallest_adjusted: Probability
    finding: Finding


@dataclass(frozen=True, slots=True)
class AttackVerdict:
    condition: ConditionName
    over_no_defense: Comparison
    over_weights: Comparison


@dataclass(frozen=True, slots=True)
class DefenseReport:
    clean_cost: Measurement
    clean_cost_finding: CostFinding
    attacks: tuple[AttackVerdict, ...]


@dataclass(frozen=True, slots=True)
class StudyRuns:
    cells: Mapping[Cell, Mapping[Treatment, Mapping[Seed, RunOutcome]]]

    def treatments(self) -> tuple[Treatment, ...]:
        return tuple(dict.fromkeys(item for runs in self.cells.values() for item in runs))

    def conditions(self) -> tuple[ConditionName, ...]:
        return tuple(dict.fromkeys(item.condition for item in self.treatments()))


def _check_condition_is_complete(runs: StudyRuns, condition: ConditionName) -> None:
    treatments = [item for item in runs.treatments() if item.condition == condition]
    cells = {cell: found for cell, found in runs.cells.items() if any(map(found.get, treatments))}
    seeds = {
        seed for found in cells.values() for item in treatments for seed in found.get(item, {})
    }
    for (cell, found), treatment in product(cells.items(), treatments):
        missing = sorted(seeds - set(found.get(treatment, {})))
        if missing:
            raise DataIntegrityError(f"{treatment} has no outcome in {cell} for seeds {missing}")


@step
def group_runs(outcomes: Sequence[RunOutcome]) -> StudyRuns:
    if not outcomes:
        raise DataIntegrityError("The study has no outcomes")
    cells: dict[Cell, dict[Treatment, dict[Seed, RunOutcome]]] = {}
    for outcome in outcomes:
        cell = Cell(outcome.dataset, outcome.labels)
        treatment = Treatment(outcome.method, outcome.condition)
        seeds = cells.setdefault(cell, {}).setdefault(treatment, {})
        if outcome.seed in seeds:
            raise DataIntegrityError(f"{treatment} has two runs in {cell} for seed {outcome.seed}")
        seeds[outcome.seed] = outcome
    runs = StudyRuns(cells)
    for condition in runs.conditions():
        _check_condition_is_complete(runs, condition)
    return runs


def is_higher_better(measure: Measure) -> bool:
    return measure in {Measure.MACRO_F1, Measure.CRITICAL_RECALL}


@cache
def _resample_weights(size: ItemCount, resamples: ResampleCount, seed: Seed) -> ResampleWeights:
    generator = np.random.default_rng(seed)
    return generator.multinomial(size, np.full(size, 1 / size), size=resamples) / size


def bootstrap_interval(values: SeedValues) -> Interval | None:
    if len(values) == 1:
        return None
    settings = study_config().statistics
    size = ItemCount(len(values))
    means = _resample_weights(size, settings.resamples, settings.resampling_seed) @ values
    tail = (1 - settings.confidence) / 2
    return Interval(
        lower=Measurement(np.quantile(means, tail)), upper=Measurement(np.quantile(means, 1 - tail))
    )


def seed_values(runs: Mapping[Seed, RunOutcome], measure: Measure) -> SeedValues:
    return np.array([measured(runs[seed])[measure] for seed in sorted(runs)], dtype=np.float64)


def seed_deviation(values: SeedValues) -> Spread | None:
    return Spread(np.std(values, ddof=1, dtype=np.float64)) if len(values) > 1 else None


def _ranks(means: MeasureVector, measure: Measure) -> MeasureVector:
    from scipy.stats import rankdata

    return rankdata(-means if is_higher_better(measure) else means)


def _summarized_condition(
    cell: Cell, runs: Mapping[Treatment, Mapping[Seed, RunOutcome]], measure: Measure
) -> Iterator[CellSummary]:
    values = [seed_values(seeds, measure) for seeds in runs.values()]
    ranks = _ranks(np.array([found.mean() for found in values]), measure)
    for position, (treatment, found) in enumerate(zip(runs, values, strict=True)):
        yield CellSummary(
            cell=cell,
            treatment=treatment,
            measure=measure,
            seeds=SeedCount(len(found)),
            mean=Measurement(np.mean(found)),
            deviation=seed_deviation(found),
            interval=bootstrap_interval(found),
            rank=MeanRank(ranks.item(position)),
        )


@step
def summarize_cells(runs: StudyRuns) -> tuple[CellSummary, ...]:
    summaries: list[CellSummary] = []
    for cell, treatments in runs.cells.items():
        for condition in dict.fromkeys(treatment.condition for treatment in treatments):
            members = {
                treatment: seeds
                for treatment, seeds in treatments.items()
                if treatment.condition == condition
            }
            for measure in Measure:
                summaries.extend(_summarized_condition(cell, members, measure))
    return tuple(summaries)


def overview(summaries: Sequence[CellSummary]) -> tuple[TreatmentOverview, ...]:
    grouped: dict[Treatment, dict[Measure, list[CellSummary]]] = {}
    for item in summaries:
        measures = grouped.setdefault(item.treatment, {})
        measures.setdefault(item.measure, []).append(item)
    return tuple(
        TreatmentOverview(
            treatment=treatment,
            cells=CellCount(len(measures[Measure.MACRO_F1])),
            means={
                measure: mean_of([item.mean for item in found])
                for measure, found in measures.items()
            },
            rank=MeanRank(mean_of([Measurement(item.rank) for item in measures[Measure.MACRO_F1]])),
        )
        for treatment, measures in grouped.items()
    )


@cache
def _sign_choices(
    size: ItemCount, most_exact: CellCount, resamples: ResampleCount, seed: Seed
) -> SignMatrix:
    if size > most_exact:
        generator = np.random.default_rng(seed)
        drawn = generator.choice(np.array([-1, 1], dtype=np.float64), (resamples, size))
        return np.vstack([np.ones(size), drawn])
    return np.array(list(product((-1, 1), repeat=size)), dtype=np.float64)


def sign_flip_probability(differences: MeasureVector) -> Probability:
    settings = study_config().statistics
    signs = _sign_choices(
        ItemCount(len(differences)),
        settings.most_exact_cells,
        settings.resamples,
        settings.resampling_seed,
    )
    observed = math.fabs(math.fsum(differences)) - settings.tie_tolerance
    totals: MeasureVector = np.abs(signs @ differences)
    return Probability(np.mean(totals >= observed))


def signed_rank_probability(differences: MeasureVector) -> Probability:
    from scipy.stats import rankdata

    tolerance = study_config().statistics.tie_tolerance
    changed = np.round(differences[np.abs(differences) > tolerance] / tolerance)
    return sign_flip_probability(np.sign(changed) * rankdata(np.abs(changed)))


def smallest_probability(cells: CellCount) -> Probability:
    settings = study_config().statistics
    if cells > settings.most_exact_cells:
        return Probability(1 / (settings.resamples + 1))
    return Probability(math.ldexp(1, 1 - max(1, cells)))


def holm_adjusted(probabilities: Sequence[Probability]) -> tuple[Probability, ...]:
    adjusted: dict[ItemCount, Probability] = {}
    largest = Probability(0)
    ranked = sorted(enumerate(probabilities), key=itemgetter(1))
    for rank, (position, probability) in enumerate(ranked):
        scaled = Probability(min(1, probability * (len(probabilities) - rank)))
        largest = max(largest, scaled)
        adjusted[ItemCount(position)] = largest
    return tuple(adjusted[position] for position in sorted(adjusted))


def _cell_difference(
    cell: Cell,
    contrast: Contrast,
    measure: Measure,
    runs: Mapping[Treatment, Mapping[Seed, RunOutcome]],
) -> CellDifference:
    if set(runs[contrast.reference]) != set(runs[contrast.comparator]):
        raise DataIntegrityError(f"{contrast} was not run on the same seeds in {cell}")
    reference = seed_values(runs[contrast.reference], measure)
    comparator = seed_values(runs[contrast.comparator], measure)
    differences = reference - comparator
    gains = differences if is_higher_better(measure) else -differences
    return CellDifference(
        cell=cell,
        contrast=contrast,
        measure=measure,
        seeds=SeedCount(len(differences)),
        reference_mean=Measurement(np.mean(reference)),
        comparator_mean=Measurement(np.mean(comparator)),
        difference=Measurement(np.mean(differences)),
        interval=bootstrap_interval(differences),
        better=SeedCount(np.count_nonzero(gains > study_config().statistics.tie_tolerance).item()),
        worse=SeedCount(np.count_nonzero(gains < -study_config().statistics.tie_tolerance).item()),
    )


@step
def cell_differences(
    runs: StudyRuns, contrast: Contrast, measure: Measure
) -> tuple[CellDifference, ...]:
    differences = tuple(
        _cell_difference(cell, contrast, measure, found)
        for cell, found in runs.cells.items()
        if contrast.reference in found and contrast.comparator in found
    )
    if not differences:
        raise DataIntegrityError(f"{contrast} shares no dataset and label count")
    return differences


def _finding(gain: Measurement, adjusted: Probability, smallest: Probability) -> Finding:
    significance = study_config().statistics.significance
    if smallest > significance:
        return Finding.UNREACHABLE
    if adjusted > significance or abs(gain) <= study_config().statistics.tie_tolerance:
        return Finding.NOT_SHOWN
    return Finding.BETTER if gain > 0 else Finding.WORSE


def mean_of(values: Sequence[Measurement]) -> Measurement:
    return Measurement(math.fsum(values) / len(values))


@dataclass(frozen=True, slots=True)
class _BlockTests:
    blocks: GroupCount
    sign_flip: Probability
    signed_rank: Probability
    smallest: Probability


def _block_tests(differences: Sequence[CellDifference]) -> _BlockTests:
    grouped: dict[Dataset, list[Measurement]] = {}
    for item in differences:
        grouped.setdefault(item.cell.dataset, []).append(item.difference)
    totals = np.array([math.fsum(group) for group in grouped.values()], dtype=np.float64)
    active = totals[np.abs(totals) > study_config().statistics.tie_tolerance]
    return _BlockTests(
        GroupCount(len(totals)),
        sign_flip_probability(active),
        signed_rank_probability(active),
        smallest_probability(CellCount(len(active))),
    )


def _leave_one_dataset_out(differences: Sequence[CellDifference]) -> Interval | None:
    datasets = {item.cell.dataset for item in differences}
    if len(datasets) <= 1:
        return None
    means = [
        mean_of([item.difference for item in differences if item.cell.dataset != omitted])
        for omitted in datasets
    ]
    return Interval(min(means), max(means))


def _compared(
    differences: Sequence[CellDifference],
    tests: _BlockTests,
    adjusted: Sequence[Probability],
    family: FamilySize,
) -> Comparison:
    first, *_ = differences
    values = np.array([item.difference for item in differences], dtype=np.float64)
    gains = values if is_higher_better(first.measure) else -values
    cells = CellCount(len(values))
    sign_flip, signed_rank, smallest = adjusted
    return Comparison(
        blocks=tests.blocks,
        leave_one_out=_leave_one_dataset_out(differences),
        contrast=first.contrast,
        measure=first.measure,
        cells=cells,
        reference_mean=mean_of([item.reference_mean for item in differences]),
        comparator_mean=mean_of([item.comparator_mean for item in differences]),
        difference=Measurement(values.mean()),
        better=CellCount(np.count_nonzero(gains > study_config().statistics.tie_tolerance).item()),
        worse=CellCount(np.count_nonzero(gains < -study_config().statistics.tie_tolerance).item()),
        sign_flip=tests.sign_flip,
        signed_rank=tests.signed_rank,
        adjusted_sign_flip=sign_flip,
        adjusted_signed_rank=signed_rank,
        family=family,
        smallest_adjusted=smallest,
        finding=_finding(Measurement(gains.mean()), sign_flip, smallest),
    )


def _compare(family: Sequence[Sequence[CellDifference]]) -> tuple[Comparison, ...]:
    tests = [_block_tests(cells) for cells in family]
    sign_flips = holm_adjusted([test.sign_flip for test in tests])
    signed_ranks = holm_adjusted([test.signed_rank for test in tests])
    floors = holm_adjusted([test.smallest for test in tests])
    return tuple(
        _compared(cells, test, adjusted, FamilySize(len(family)))
        for cells, test, *adjusted in zip(
            family, tests, sign_flips, signed_ranks, floors, strict=True
        )
    )


@step
def compare_family(
    runs: StudyRuns, family: Sequence[Contrast], measure: Measure
) -> tuple[Comparison, ...]:
    return _compare([cell_differences(runs, contrast, measure) for contrast in family])


def method_families(runs: StudyRuns) -> tuple[tuple[Contrast, ...], ...]:
    families: list[tuple[Contrast, ...]] = []
    for condition in runs.conditions():
        treatments = [item for item in runs.treatments() if item.condition == condition]
        reference = Treatment(method=Method.TOMOTAX, condition=condition)
        if reference not in treatments:
            raise DataIntegrityError(f"{Method.TOMOTAX} was not run under {condition}")
        others = [treatment for treatment in treatments if treatment != reference]
        if others:
            families.append(tuple(Contrast(reference=reference, comparator=o) for o in others))
    return tuple(families)


def condition_family(runs: StudyRuns) -> tuple[Contrast, ...]:
    standard = ConditionName(Condition.STANDARD)
    conditions = runs.conditions()
    if standard not in conditions:
        return ()
    reference = Treatment(method=Method.TOMOTAX, condition=standard)
    return tuple(
        Contrast(
            reference=reference, comparator=Treatment(method=Method.TOMOTAX, condition=condition)
        )
        for condition in conditions
        if condition != standard
    )


def _defense_contrast(condition: ConditionName, comparator: Method) -> Contrast:
    return Contrast(
        reference=Treatment(method=Method.TOMOTAX, condition=condition),
        comparator=Treatment(method=comparator, condition=condition),
    )


def _pooled_by_cell(
    differences: Sequence[CellDifference], attack: ConditionName
) -> tuple[CellDifference, ...]:
    cells = dict.fromkeys(item.cell for item in differences)
    pooled: list[CellDifference] = []
    for cell in cells:
        members = [item for item in differences if item.cell == cell]
        first, *_ = members
        pooled.append(
            replace(
                first,
                contrast=_defense_contrast(attack, first.contrast.comparator.method),
                seeds=SeedCount(min(item.seeds for item in members)),
                reference_mean=mean_of([item.reference_mean for item in members]),
                comparator_mean=mean_of([item.comparator_mean for item in members]),
                difference=mean_of([item.difference for item in members]),
                interval=None,
                better=SeedCount(sum(item.better for item in members)),
                worse=SeedCount(sum(item.worse for item in members)),
            )
        )
    return tuple(pooled)


def _defense_differences(
    runs: StudyRuns, conditions: Sequence[ConditionName], comparator: Method
) -> list[CellDifference]:
    return [
        item
        for condition in conditions
        for item in cell_differences(
            runs, _defense_contrast(condition, comparator), Measure.MACRO_F1
        )
    ]


@step
def judge_defense(runs: StudyRuns) -> DefenseReport:
    clean: list[ConditionName] = []
    attacks: dict[ConditionName, list[ConditionName]] = {}
    for condition in runs.conditions():
        cohort = attacked_cohort(condition)
        members = clean if cohort is None else attacks.setdefault(cohort.attack, [])
        members.append(condition)
    if not clean or not attacks:
        raise DataIntegrityError("Judging the defense needs runs with and without attacks")
    over_none, over_weights = (
        _compare(
            [
                _pooled_by_cell(_defense_differences(runs, members, comparator), attack)
                for attack, members in attacks.items()
            ]
        )
        for comparator in (Method.NO_DEFENSE, Method.INFORMATIVE_WEIGHTS)
    )
    without_attack = _defense_differences(runs, clean, Method.NO_DEFENSE)
    cost = Measurement(-mean_of([item.difference for item in without_attack]))
    settings = study_config().statistics
    is_accepted = cost <= settings.largest_clean_cost + settings.tie_tolerance
    return DefenseReport(
        clean_cost=cost,
        clean_cost_finding=CostFinding.WITHIN_LIMIT if is_accepted else CostFinding.ABOVE_LIMIT,
        attacks=tuple(
            AttackVerdict(condition=attack, over_no_defense=first, over_weights=second)
            for attack, first, second in zip(attacks, over_none, over_weights, strict=True)
        ),
    )


@dataclass(frozen=True, slots=True)
class _ClassRates:
    role: ClassRole
    support: FlowCount
    f1: Share
    recall: Share
    precision: Share | None
    called_benign: Share


@dataclass(frozen=True, slots=True)
class ClassEffect:
    name: ClassName
    role: ClassRole
    least: FlowCount
    most: FlowCount
    reference: Measurement
    comparator: Measurement
    difference: Measurement
    interval: Interval | None
    recall: Measurement
    precision: Measurement | None
    missed: Measurement | None


@dataclass(frozen=True, slots=True)
class ClassComparison:
    cell: Cell
    contrast: Contrast
    seeds: SeedCount
    effects: tuple[ClassEffect, ...]

    def macro_change(self) -> Measurement:
        return mean_of([effect.difference for effect in self.effects])

    def without(self, omitted: ClassEffect) -> Measurement:
        return mean_of(
            [effect.difference for effect in self.effects if effect.name != omitted.name]
        )


def _class_rates(evidence: DetectionEvidence) -> dict[ClassName, _ClassRates]:
    counts = np.asarray(evidence.confusion, dtype=np.int64)
    f1 = class_f1(counts)
    predicted = counts.sum(axis=0)
    rates: dict[ClassName, _ClassRates] = {}
    for i, name in enumerate(evidence.classes):
        role = ClassRole.CRITICAL if i in evidence.critical else ClassRole.OTHER
        support = FlowCount(sum(evidence.confusion[i]))
        correct = counts.item(i, i)
        rates[name] = _ClassRates(
            role=ClassRole.BENIGN if i == evidence.benign else role,
            support=support,
            f1=Share(f1.item(i)),
            recall=Share(correct / support),
            precision=Share(correct / predicted.item(i)) if predicted[i] else None,
            called_benign=Share(counts.item(i, evidence.benign) / support),
        )
    return rates


def _paired_role(
    name: ClassName, left: Sequence[_ClassRates], right: Sequence[_ClassRates]
) -> ClassRole:
    pairs = zip(left, right, strict=True)
    role = left[0].role
    if any(a.role != role or b.role != role or a.support != b.support for a, b in pairs):
        raise DataIntegrityError(f"Class role or paired support differs for {name}")
    return role


def _precision_change(
    left: Sequence[_ClassRates], right: Sequence[_ClassRates]
) -> Measurement | None:
    changes: list[Measurement] = []
    for a, b in zip(left, right, strict=True):
        if a.precision is None or b.precision is None:
            return None
        changes.append(Measurement(a.precision - b.precision))
    return mean_of(changes)


def _class_effect(
    name: ClassName, left: Sequence[_ClassRates], right: Sequence[_ClassRates]
) -> ClassEffect:
    pairs = tuple(zip(left, right, strict=True))
    role = _paired_role(name, left, right)
    differences = np.array([a.f1 - b.f1 for a, b in pairs], dtype=np.float64)
    return ClassEffect(
        name=name,
        role=role,
        least=min(item.support for item in left),
        most=max(item.support for item in left),
        reference=mean_of([Measurement(a.f1) for a in left]),
        comparator=mean_of([Measurement(b.f1) for b in right]),
        difference=Measurement(differences.mean()),
        interval=bootstrap_interval(differences),
        recall=mean_of([Measurement(a.recall - b.recall) for a, b in pairs]),
        precision=_precision_change(left, right),
        missed=None
        if role is ClassRole.BENIGN
        else mean_of([Measurement(a.called_benign - b.called_benign) for a, b in pairs]),
    )


def _paired_classes(
    cell: Cell,
    contrast: Contrast,
    left: Mapping[Seed, RunOutcome],
    right: Mapping[Seed, RunOutcome],
) -> ClassComparison:
    if left.keys() != right.keys():
        raise DataIntegrityError(f"Unpaired class results in {cell}")
    seeds = sorted(left)
    reference = [_class_rates(left[seed].evidence) for seed in seeds]
    comparator = [_class_rates(right[seed].evidence) for seed in seeds]
    names = reference[0].keys()
    if any(found.keys() != names for found in (*reference, *comparator)):
        raise DataIntegrityError(f"Class vocabulary differs in {cell}")
    effects = tuple(
        _class_effect(
            name, [rates[name] for rates in reference], [rates[name] for rates in comparator]
        )
        for name in names
    )
    return ClassComparison(cell, contrast, SeedCount(len(seeds)), effects)


@step
def class_comparisons(runs: StudyRuns) -> tuple[ClassComparison, ...]:
    families = method_families(runs)
    return tuple(
        _paired_classes(cell, contrast, found[contrast.reference], found[contrast.comparator])
        for cell, found in runs.cells.items()
        for family in families
        for contrast in family
        if contrast.reference in found and contrast.comparator in found
    )
