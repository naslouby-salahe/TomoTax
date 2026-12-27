from tests.support.outcomes import ATTACKED, SAMPLE, scored, small_study, synthetic_counts
from tomotax.evaluation.statistics import (
    compare_family,
    condition_family,
    group_runs,
    judge_defense,
    method_families,
    overview,
    summarize_cells,
)
from tomotax.experiment.deployment import Deployment
from tomotax.reporting.latex import (
    comparisons_latex,
    defense_latex,
    deployment_latex,
    escaped,
    overview_latex,
    summary_latex,
)
from tomotax.types import (
    Condition,
    Dataset,
    DisplayText,
    Kibibytes,
    LabelCount,
    LatencyMicroseconds,
    Measure,
    Method,
    ProcessorName,
)

RUNS = group_runs(small_study((Condition.STANDARD, ATTACKED)))


def test_every_method_and_measure_stands_in_the_main_table() -> None:
    text = overview_latex(overview(summarize_cells(RUNS)))
    assert text.count(r"\begin{table*}") == 2
    assert text.count("Benign FPR") == text.count("Model exchange KiB") == 2
    for name in ("TomoTax &", "No defense &", "Stacking &", "Informative weights &"):
        assert text.count(name) == 2


def test_the_summary_shows_spread_interval_and_seeds() -> None:
    text = summary_latex(summarize_cells(RUNS))
    assert text.count(r"\begin{table*}") == 4
    assert "TON-IoT, 5 labels per class, standard" in text
    assert r"0.750 $\pm$ 0.071" in text
    assert "[0.700, 0.800]" in text
    assert r"over 2 seeds, with the 95\% bootstrap interval" in text


def test_a_single_seed_has_no_spread() -> None:
    runs = group_runs([item for item in small_study() if item.seed == 0])
    text = summary_latex(summarize_cells(runs))
    assert "0.700 &" in text
    assert "[" not in text.split(r"\midrule")[1].split(r"\bottomrule")[0]


def test_comparisons_say_when_nothing_can_be_significant() -> None:
    families = [compare_family(RUNS, item, Measure.MACRO_F1) for item in method_families(RUNS)]
    text = comparisons_latex(families)
    assert text.count("Too few datasets") == 6
    assert "after excluding tied dataset totals is 1, so no sign-flip test" in text


def test_changed_conditions_are_named_in_the_rows() -> None:
    text = comparisons_latex([compare_family(RUNS, condition_family(RUNS), Measure.MACRO_F1)])
    assert "Random labels, 1 of 4 peers & 0.750 & 0.750 & $+0.0000$ & 0 & 0 & 2" in text


def test_the_defense_table_states_the_cost_without_attack() -> None:
    text = defense_latex(judge_defense(RUNS))
    assert "costs -0.0300, within limit of 0.005" in text
    assert "Random labels & 2 & $+0.0300$" in text


def test_the_deployment_table_names_the_processor() -> None:
    measured = Deployment(
        sample=SAMPLE,
        support=synthetic_counts(0.5).support(),
        dataset=Dataset.TON_IOT,
        labels=LabelCount(5),
        model_size=Kibibytes(3100),
        single_flow=LatencyMicroseconds(150),
        batched_flow=LatencyMicroseconds(20.04),
        processor=ProcessorName("Small Chip"),
    )
    text = deployment_latex([measured])
    assert "one thread of Small Chip" in text
    assert "TON-IoT & 5 & 3100 & 150.0 & 20.0" in text


def test_characters_with_a_meaning_in_latex_are_escaped() -> None:
    assert escaped(DisplayText("a_b & 5% #1 {x} ±")) == r"a\_b \& 5\% \#1 \{x\} $\pm$"


def test_caption_uses_the_family_bound_even_when_first_comparison_is_tied() -> None:
    runs = group_runs(
        [
            row.model_copy(update={"dataset": dataset})
            for dataset in Dataset
            for method, score in (
                (Method.TOMOTAX, 0.8),
                (Method.STACKING, 0.8),
                (Method.LOCAL_TREES, 0.5),
            )
            for row in scored(method, [score])
        ]
    )
    (family,) = method_families(runs)
    comparisons = compare_family(runs, family, Measure.MACRO_F1)
    assert [item.smallest_adjusted for item in comparisons] == [1, 0.25]
    assert "after excluding tied dataset totals is 0.25" in comparisons_latex([comparisons])
