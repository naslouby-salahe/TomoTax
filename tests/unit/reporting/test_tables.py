import csv
import json

import numpy as np

from tests.support.layouts import standard_layout
from tests.support.outcomes import ATTACKED, SAMPLE, outcome, scored, small_study, synthetic_counts
from tests.support.workspace import change_presentation
from tomotax.core.label_maps import CodeStatistics
from tomotax.datasets.flows import CategoryCoverage
from tomotax.evaluation.metrics import ClassRoles, collect_evidence, measure_detection
from tomotax.evaluation.predictions import ScoreTrace, store_scores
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
from tomotax.experiment.inspection import ClassInformation, InformationReport, SiteReport
from tomotax.reporting.tables import (
    comparisons_latex,
    csv_text,
    dataset_label,
    defense_latex,
    deployment_latex,
    escaped,
    information_table,
    measure_label,
    method_label,
    operating_table,
    overview_latex,
    ranking_table,
    runs_table,
    seed_summary_table,
    sites_table,
    summary_latex,
)
from tomotax.types import (
    ClassCount,
    ClassIndex,
    ClassName,
    CodeDistance,
    Condition,
    Dataset,
    DisplayText,
    FileDigest,
    Information,
    ItemCount,
    Kibibytes,
    LabelCount,
    LatencyMicroseconds,
    MapRank,
    Measure,
    Method,
    ProcessorName,
    Share,
    SiteCount,
)

OUTCOMES = (outcome(0, 0.4), outcome(1, 0.6), outcome(0, 0.7, labels=10))


def test_ranking_table_retains_seed_support_and_score_provenance() -> None:
    names = tuple(map(ClassName, ("normal", "attack")))
    trace = ScoreTrace(
        SAMPLE,
        names,
        np.arange(4),
        np.array([0, 0, 1, 1]),
        np.array([[0.9, 0.1], [0.5, 0.5], [0.65, 0.35], [0.2, 0.8]]),
    )
    roles = ClassRoles(ClassIndex(0), (ClassIndex(1),))
    evidence = collect_evidence(trace.probabilities, trace.classes, roles, names)
    item = outcome(0, 0.5).model_copy(
        update={
            "score": store_scores(FileDigest("c" * 64), trace),
            "evidence": evidence,
            "detection": measure_detection(evidence),
        }
    )
    assert item.score is not None
    rows = list(csv.DictReader(csv_text(ranking_table((item,))).splitlines()))
    assert len(rows) == 3
    by_target = {row["rank_target"]: row for row in rows}
    attack = by_target["class: attack"]
    assert (attack["seed"], attack["positives"], attack["negatives"]) == ("0", "2", "2")
    assert float(attack["roc_auc"]) == 0.75
    assert by_target["malicious versus benign"]["average_precision"] == attack["average_precision"]
    assert attack["score_digest"] == item.score.content
    assert ranking_table((OUTCOMES[0],)) == []
    operating = list(csv.DictReader(csv_text(operating_table((item,))).splitlines()))
    by_threshold = {row["threshold"]: row for row in operating}
    middle = by_threshold["0.5"]
    assert (middle["true_positives"], middle["false_positives"]) == ("1", "1")
    assert (middle["true_negatives"], middle["false_negatives"]) == ("1", "1")
    assert (middle["true_positive_rate"], middle["false_positive_rate"]) == ("0.5", "0.5")
    assert middle["precision"] == "0.5"
    assert by_threshold["0.9"]["precision"] == ""


def test_the_runs_table_has_one_row_for_each_run() -> None:
    rows = list(csv.DictReader(csv_text(runs_table(OUTCOMES)).splitlines()))
    assert [row["seed"] for row in rows] == ["0", "1", "0"]
    assert float(rows[1]["total_payload_kibibytes"]) == 12.5
    assert float(rows[1]["macro_f1"]) == 0.6
    assert rows[1]["data_digest"] == OUTCOMES[1].sample.data
    assert rows[1]["partition_digest"] == OUTCOMES[1].sample.partition
    assert float(rows[1]["benign_false_positive_rate"]) == 0.1


def test_the_summary_averages_over_seeds_only() -> None:
    rows = {
        row["labels_per_class"]: row
        for row in csv.DictReader(csv_text(seed_summary_table(OUTCOMES)).splitlines())
    }
    assert rows["5"]["seeds"] == "2"
    assert rows["5"]["macro_f1"] == "0.5000 ± 0.1414"
    assert rows["10"]["macro_f1"] == "0.7000"


def test_names_without_a_label_stay_readable() -> None:
    for names in ("datasets", "measures", "methods"):
        change_presentation(names, value={})
    assert dataset_label(Dataset.TON_IOT) == "ton iot"
    assert measure_label(Measure.MACRO_F1) == "macro f1"
    assert method_label(Method.NO_DEFENSE) == "no defense"


def test_csv_preserves_a_rare_false_alarm_and_unrounded_scores() -> None:
    item = outcome(0, 2 / 3)
    rates = item.detection.model_copy(update={"benign_false_positive_rate": 1 / 3000000})
    raw = csv_text(runs_table([item.model_copy(update={"detection": rates})]))
    (row,) = csv.DictReader(raw.splitlines())
    assert float(row["benign_false_positive_rate"]) == 1 / 3000000
    assert float(row["macro_f1"]) == 2 / 3


INFORMATION = InformationReport(
    layout=standard_layout(seed=2),
    classes=tuple(
        ClassInformation(
            name=ClassName(name),
            information=Information(0.25),
            prior_f1=Share(0.5),
            fused_f1=Share(0.75),
        )
        for name in ("ddos", "xss")
    ),
)
SITES = SiteReport(
    layout=standard_layout(),
    peers=SiteCount(4),
    coverage=CategoryCoverage(retained_locally=ItemCount(55), displaced=ItemCount(9)),
    classes=ClassCount(10),
    codes=CodeStatistics(
        rank=MapRank(9),
        smallest_distance=CodeDistance(0),
        collisions=((ClassName("injection"), ClassName("xss")),),
    ),
    recoverable_classes=ItemCount(8),
    unshifted_gap=Share(0.1),
    benign_share=Share(0.9),
)


def test_every_class_has_its_own_row_with_the_information_it_gained() -> None:
    rows = list(csv.DictReader(csv_text(information_table([INFORMATION])).splitlines()))
    assert [row["class"] for row in rows] == ["ddos", "xss"]
    assert rows[0]["information"] == "0.25"
    assert (rows[0]["condition"], rows[0]["seed"]) == ("standard", "2")


def test_the_sites_table_shows_rank_distance_and_recovery() -> None:
    [row] = csv.DictReader(csv_text(sites_table([SITES])).splitlines())
    assert (row["map_rank"], row["smallest_code_distance"]) == ("9", "0")
    assert (row["locally_retained_category_cells"], row["displaced_category_cells"]) == ("55", "9")
    assert json.loads(row["identical_peer_codes"]) == [["injection", "xss"]]
    assert (row["recoverable_classes"], row["mixture_gap_without_label_shift"]) == ("8", "0.1")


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
