import math

import numpy as np
import pytest

from tests.support.outcomes import outcome, scored
from tests.support.workspace import change_study
from tomotax.evaluation.metrics import ClassRoles, collect_evidence, measure_detection
from tomotax.evaluation.outcomes import RunOutcome
from tomotax.evaluation.statistics import (
    bootstrap_interval,
    cell_differences,
    class_comparisons,
    compare_family,
    condition_family,
    group_runs,
    holm_adjusted,
    judge_defense,
    method_families,
    overview,
    sign_flip_probability,
    signed_rank_probability,
    smallest_probability,
    summarize_cells,
)
from tomotax.types import (
    CellCount,
    ClassIndex,
    ClassName,
    ClassRole,
    CostFinding,
    DataIntegrityError,
    Dataset,
    Finding,
    Measure,
    Method,
    Probability,
)

LABELS = range(1, 13)


def _study(gain: float, comparator: Method = Method.STACKING) -> list[RunOutcome]:
    found: list[RunOutcome] = []
    for labels in LABELS:
        found += scored(comparator, [0.5, 0.6], labels)
        found += scored(Method.TOMOTAX, [0.5 + gain, 0.6 + gain], labels)
    return found


def test_the_sign_flip_test_matches_a_count_by_hand() -> None:
    assert sign_flip_probability(np.array([1.0, 1.0, 1.0])) == 2 / 8
    assert sign_flip_probability(np.array([3.0, -1.0, 1.0])) == 6 / 8
    assert sign_flip_probability(np.zeros(4)) == 1


def test_the_signed_rank_test_agrees_with_scipy() -> None:
    from scipy.stats import wilcoxon

    differences = np.random.default_rng(0).normal(0.4, 1, 10)
    expected = wilcoxon(differences, method="exact").pvalue
    assert signed_rank_probability(differences) == pytest.approx(expected)


def test_a_signed_rank_test_without_any_change_shows_nothing() -> None:
    assert signed_rank_probability(np.zeros(5)) == 1


def test_many_cells_are_tested_with_drawn_signs() -> None:
    change_study("statistics", "most_exact_cells", value=4)
    change_study("statistics", "resamples", value=999)
    assert sign_flip_probability(np.ones(30)) == smallest_probability(CellCount(30)) == 1 / 1000
    assert sign_flip_probability(np.tile([1.0, -1.0], 10)) == 1


def test_holm_adjusts_every_comparison_and_keeps_the_order() -> None:
    found = holm_adjusted([Probability(value) for value in (0.03, 0.01, 0.04, 0.9)])
    assert found == pytest.approx((0.09, 0.04, 0.09, 0.9))
    assert holm_adjusted([Probability(0.6), Probability(0.7)]) == (1, 1)


def test_the_interval_holds_the_mean_and_needs_two_seeds() -> None:
    values = np.array([0.1, 0.2, 0.6])
    found = bootstrap_interval(values)
    assert found is not None
    assert 0.1 <= found.lower < values.mean() < found.upper <= 0.6
    assert bootstrap_interval(np.array([0.3])) is None


def test_methods_are_ranked_within_a_cell_in_the_right_direction() -> None:
    runs = group_runs([*scored(Method.TOMOTAX, [0.5, 0.7]), *scored(Method.STACKING, [0.8, 0.9])])
    summaries = summarize_cells(runs)
    ranks = {(item.treatment.method, item.measure): item.rank for item in summaries}
    assert ranks[Method.STACKING, Measure.MACRO_F1] == 1
    assert ranks[Method.TOMOTAX, Measure.MACRO_F1] == 2
    assert ranks[Method.TOMOTAX, Measure.BENIGN_FALSE_POSITIVE_RATE] == 1.5
    first = summaries[0]
    assert (first.seeds, first.mean) == (2, pytest.approx(0.6))
    assert first.deviation == pytest.approx(math.sqrt(0.02))
    assert [(item.cells, item.rank) for item in overview(summaries)] == [(1, 2), (1, 1)]


@pytest.mark.parametrize(
    ("gain", "finding"),
    [(0.1, Finding.BETTER), (-0.1, Finding.WORSE), (0.0, Finding.NOT_SHOWN)],
)
def test_wins_and_losses_are_found_over_cells(gain: float, finding: Finding) -> None:
    runs = group_runs(_study(gain))
    (family,) = method_families(runs)
    (found,) = compare_family(runs, family, Measure.MACRO_F1)
    assert found.cells == 12
    assert found.difference == pytest.approx(gain)
    assert found.finding is Finding.UNREACHABLE
    assert found.blocks == 1
    assert found.leave_one_out is None
    assert found.smallest_adjusted == found.sign_flip == found.signed_rank == 1
    assert found.better == (12 if finding is Finding.BETTER else 0)
    assert found.worse == (12 if finding is Finding.WORSE else 0)


def test_label_budgets_share_a_sign_within_each_dataset() -> None:
    runs = group_runs(
        [
            item.model_copy(update={"dataset": dataset})
            for dataset in Dataset
            for item in _study(0.1)
        ]
    )
    (family,) = method_families(runs)
    (found,) = compare_family(runs, family, Measure.MACRO_F1)
    assert (found.cells, found.blocks) == (48, 4)
    assert found.sign_flip == found.signed_rank == found.smallest_adjusted == 0.125
    assert found.finding is Finding.UNREACHABLE


def test_few_cells_can_never_show_a_difference() -> None:
    outcomes = [*scored(Method.TOMOTAX, [0.9, 0.9]), *scored(Method.STACKING, [0.1, 0.1])]
    runs = group_runs(outcomes)
    (family,) = method_families(runs)
    (found,) = compare_family(runs, family, Measure.MACRO_F1)
    assert (found.smallest_adjusted, found.finding) == (1, Finding.UNREACHABLE)
    (cell,) = cell_differences(runs, family[0], Measure.MACRO_F1)
    assert (cell.seeds, cell.better, cell.worse) == (2, 2, 0)


def test_a_lower_false_positive_rate_counts_as_better() -> None:
    changed = [
        item.model_copy(
            update={
                "detection": item.detection.model_copy(update={"benign_false_positive_rate": 0.05})
            }
        )
        if item.method is Method.TOMOTAX
        else item
        for item in _study(0)
    ]
    runs = group_runs(changed)
    (family,) = method_families(runs)
    (found,) = compare_family(runs, family, Measure.BENIGN_FALSE_POSITIVE_RATE)
    assert found.difference < 0
    assert (found.better, found.finding) == (12, Finding.UNREACHABLE)


def test_missing_and_repeated_outcomes_are_rejected() -> None:
    complete = [*scored(Method.TOMOTAX, [0.5, 0.6]), *scored(Method.STACKING, [0.5, 0.6])]
    with pytest.raises(DataIntegrityError, match="no outcomes"):
        group_runs([])
    with pytest.raises(DataIntegrityError, match=r"stacking.*seeds \[1\]"):
        group_runs(complete[:-1])
    unpaired = [*complete, *scored(Method.TOMOTAX, [0.5, 0.6], labels=10)]
    with pytest.raises(DataIntegrityError, match="no outcome in"):
        group_runs(unpaired)
    repeated = [outcome(0, 0.5), outcome(0, 0.5)]
    with pytest.raises(DataIntegrityError, match="two runs"):
        group_runs(repeated)


def test_every_condition_needs_the_reference() -> None:
    with pytest.raises(DataIntegrityError, match="tomotax was not run under standard"):
        method_families(group_runs(scored(Method.STACKING, [0.5])))


def test_conditions_are_compared_with_the_standard_one() -> None:
    shifted = scored(Method.TOMOTAX, [0.4, 0.5], condition="skewed_mix")
    runs = group_runs([*scored(Method.TOMOTAX, [0.5, 0.6]), *shifted])
    (contrast,) = condition_family(runs)
    assert contrast.comparator.condition == "skewed_mix"
    assert condition_family(group_runs(shifted)) == ()
    (cell,) = cell_differences(runs, contrast, Measure.MACRO_F1)
    assert cell.difference == pytest.approx(0.1)


def test_runs_on_different_seeds_or_cells_cannot_be_paired() -> None:
    standard = scored(Method.TOMOTAX, [0.5, 0.6])
    fewer = scored(Method.TOMOTAX, [0.5], condition="skewed_mix")
    elsewhere = scored(Method.TOMOTAX, [0.5, 0.6], labels=10, condition="skewed_mix")
    for changed, reason in ((fewer, "same seeds"), (elsewhere, "shares no dataset")):
        runs = group_runs([*standard, *changed])
        (contrast,) = condition_family(runs)
        with pytest.raises(DataIntegrityError, match=reason):
            cell_differences(runs, contrast, Measure.MACRO_F1)


def _defended(clean_cost: float, gain: float) -> list[RunOutcome]:
    found: list[RunOutcome] = []
    for labels in LABELS:
        found += scored(Method.NO_DEFENSE, [0.8], labels)
        found += scored(Method.INFORMATIVE_WEIGHTS, [0.8], labels)
        found += scored(Method.TOMOTAX, [0.8 - clean_cost], labels)
        for dishonest in (1, 2):
            attacked = f"random labels, {dishonest} of 4 peers"
            found += scored(Method.NO_DEFENSE, [0.5], labels, attacked)
            found += scored(Method.INFORMATIVE_WEIGHTS, [0.5 + gain], labels, attacked)
            found += scored(Method.TOMOTAX, [0.5 + gain], labels, attacked)
    return found


def test_the_defense_counts_only_where_it_beats_no_defense() -> None:
    report = judge_defense(group_runs(_defended(0.005, 0.1)))
    (attack,) = report.attacks
    assert (attack.condition, attack.over_no_defense.cells) == ("random labels", 12)
    assert attack.over_no_defense.difference == pytest.approx(0.1)
    assert attack.over_no_defense.finding is Finding.UNREACHABLE
    assert attack.over_weights.finding is Finding.UNREACHABLE
    assert report.clean_cost == pytest.approx(0.005)
    assert report.clean_cost_finding is CostFinding.WITHIN_LIMIT


def test_a_costly_or_harmful_defense_is_reported_as_such() -> None:
    report = judge_defense(group_runs(_defended(0.006, -0.1)))
    assert report.clean_cost_finding is CostFinding.ABOVE_LIMIT
    assert report.attacks[0].over_no_defense.finding is Finding.UNREACHABLE


def test_the_defense_needs_runs_without_attack() -> None:
    attacked = [item for item in _defended(0, 0) if "peers" in item.condition]
    with pytest.raises(DataIntegrityError, match="with and without"):
        judge_defense(group_runs(attacked))


def test_holm_bound_accounts_for_unequal_numbers_of_datasets() -> None:
    outcomes: list[RunOutcome] = []
    for dataset in Dataset:
        entries = scored(Method.TOMOTAX, [0.8])
        entries += scored(Method.TOMOTAX, [0.5], condition="skewed_mix")
        if dataset != Dataset.NBAIOT:
            entries += scored(Method.TOMOTAX, [0.7], condition="balanced_mix")
        outcomes.extend(item.model_copy(update={"dataset": dataset}) for item in entries)
    runs = group_runs(outcomes)
    comparisons = compare_family(runs, condition_family(runs), Measure.MACRO_F1)
    assert [item.blocks for item in comparisons] == [4, 3]
    assert all(item.smallest_adjusted == item.adjusted_sign_flip == 0.25 for item in comparisons)


def test_dataset_sensitivity_drops_every_budget_together() -> None:
    outcomes = _study(0.1)
    outcomes.extend(
        item.model_copy(update={"dataset": Dataset.NBAIOT})
        for item in _study(-0.2)
        if item.labels == 1
    )
    runs = group_runs(outcomes)
    (family,) = method_families(runs)
    (found,) = compare_family(runs, family, Measure.MACRO_F1)
    assert found.difference == pytest.approx(1 / 13)
    assert found.leave_one_out is not None
    assert found.leave_one_out.lower == pytest.approx(-0.2)
    assert found.leave_one_out.upper == pytest.approx(0.1)


def test_zero_dataset_totals_cannot_improve_sign_flip_resolution() -> None:
    outcomes = [
        item.model_copy(update={"dataset": dataset})
        for dataset in Dataset
        for item in _study(0.1 if dataset == Dataset.TON_IOT else 0.0)
    ]
    runs = group_runs(outcomes)
    (family,) = method_families(runs)
    (result,) = compare_family(runs, family, Measure.MACRO_F1)
    assert result.blocks == 4
    assert result.smallest_adjusted == result.sign_flip == 1


def test_roundoff_does_not_count_as_a_seed_or_cell_win() -> None:
    left = scored(Method.TOMOTAX, [0.3, 0.3])
    perturbed = left[0].detection.model_copy(update={"macro_f1": 0.1 + 0.2})
    runs = group_runs(
        [
            left[0].model_copy(update={"detection": perturbed}),
            left[1],
            *scored(Method.STACKING, [0.3, 0.3]),
        ]
    )
    (family,) = method_families(runs)
    (item,) = cell_differences(runs, family[0], Measure.MACRO_F1)
    (result,) = compare_family(runs, family, Measure.MACRO_F1)
    assert item.better == item.worse == result.better == result.worse == 0
    assert result.sign_flip == result.signed_rank == 1


def _class_trial(method: Method, predicted: list[int]) -> RunOutcome:
    names = tuple(map(ClassName, ("benign", "common", "rare")))
    roles = ClassRoles(ClassIndex(0), (ClassIndex(2),))
    truth = np.repeat(np.arange(3), [900, 90, 10])
    evidence = collect_evidence(np.eye(3)[predicted], truth, roles, names)
    return outcome(0, 0.5).model_copy(
        update={"method": method, "evidence": evidence, "detection": measure_detection(evidence)}
    )


def test_one_class_can_reverse_a_macro_gain_and_hide_critical_misses() -> None:
    left = _class_trial(Method.TOMOTAX, [0] * 900 + [1] * 90 + [0] * 10)
    right = _class_trial(Method.LOCAL_TREES, [0] * 900 + [2] * 100)
    (item,) = class_comparisons(group_runs([right, left]))
    benign, common, rare = item.effects
    assert item.macro_change() == pytest.approx(left.detection.macro_f1 - right.detection.macro_f1)
    assert item.macro_change() > 0
    assert item.without(common) == pytest.approx((-10 / 1810 - 20 / 110) / 2)
    assert common.difference == 1
    assert benign.missed is None
    assert rare.role is ClassRole.CRITICAL
    assert rare.least == rare.most == 10
    assert rare.recall == -1
    assert rare.missed == 1
    assert rare.precision is None
    assert rare.interval is None


def test_class_comparisons_pair_by_seed_and_keep_supported_precision() -> None:
    left = scored(Method.TOMOTAX, [0.6, 0.8])
    right = scored(Method.LOCAL_TREES, [0.5, 0.7])
    (item,) = class_comparisons(group_runs([*left, *reversed(right)]))
    assert item.seeds == 2
    assert item.macro_change() == pytest.approx(0.1)
    for effect in item.effects:
        assert effect.precision == pytest.approx(effect.recall)
        assert effect.interval is not None
        assert effect.interval.lower == pytest.approx(effect.interval.upper)
