import numpy as np
import pytest

from tests.support.federations import shorten_study
from tests.support.layouts import standard_layout
from tests.support.raw_data import write_hosts
from tests.support.workspace import change_study
from tomotax.config import study_config
from tomotax.core.fusion import PeerView
from tomotax.datasets.sites import draw_sites
from tomotax.experiment import units
from tomotax.experiment.methods import fuse_answers, prepare_fusion
from tomotax.experiment.runs import complete_units
from tomotax.experiment.units import (
    WorkUnit,
    fusion_rule,
    own_tree_shares,
    peer_tree_share,
    prior_mode,
    student_kind,
    study_layouts,
    study_units,
    training_change,
)
from tomotax.federation.attacks import AttackPlan
from tomotax.federation.recipient import FusionTask
from tomotax.types import (
    Attack,
    ClassRatios,
    ConditionName,
    ConfigurationError,
    Dataset,
    Defense,
    LabelCount,
    LabelMap,
    MapRefinement,
    Method,
    PriorMode,
    Probabilities,
    Share,
    SiteCount,
    StudentKind,
    Study,
)


@pytest.fixture
def task() -> FusionTask:
    write_hosts(60)
    shorten_study()
    unit = WorkUnit(layout=standard_layout(), method=Method.TOMOTAX, attack=None)
    return prepare_fusion(unit, draw_sites(unit.layout))


def _refuse(*_arguments: PeerView | LabelMap | Probabilities) -> ClassRatios:
    raise AssertionError("a removed part was used")


def test_tomotax_uses_every_part() -> None:
    assert peer_tree_share(Method.TOMOTAX) == peer_tree_share(Method.PRODUCT_OF_EXPERTS) == 1
    assert training_change(Method.TOMOTAX) is None
    assert own_tree_shares(Method.TOMOTAX) == (Share(1),)
    assert prior_mode(Method.TOMOTAX) is PriorMode.SELF_DISTILLED
    assert student_kind(Method.TOMOTAX) is StudentKind.TREES
    assert fusion_rule(Method.TOMOTAX).defense is Defense.WEIGHTS_AND_CHECK
    assert fusion_rule(Method.TOMOTAX).refinement is MapRefinement.TRUST_WEIGHTED_EM


def test_every_component_variant_differs_from_tomotax_in_one_part() -> None:
    def parts(method: Method) -> tuple[object, ...]:
        rule = fusion_rule(method)
        return (
            training_change(method),
            peer_tree_share(method),
            (own_tree_shares(method), prior_mode(method)),
            (student_kind(method), method is Method.NETWORK_STUDENT),
            rule.combine,
            rule.read_map,
            rule.estimate_shift,
            rule.defense,
            rule.refinement,
            method is Method.TOMOTAX_SPECIALISTS,
        )

    full = parts(Method.TOMOTAX)
    neural = parts(Method.WITH_SHARED_PROBE)
    neural_variants = {
        Method.PEER_HEADS_ONLY,
        Method.WITH_PEER_HEADS,
        Method.NO_LOCAL_TREES,
        Method.WITH_REPRESENTATION_GATE,
        Method.NO_UPDATE_CLIPPING,
        Method.NO_PRIOR_ADJUSTMENT,
    }
    for method in study_config().studies[Study.COMPONENTS].methods:
        base = neural if method in neural_variants else full
        changed = [one != other for one, other in zip(base, parts(method), strict=True)]
        expected = method is not Method.TOMOTAX
        assert sum(changed) == expected, method


@pytest.mark.parametrize(
    ("methods", "part"),
    [
        ((Method.TOMOTAX, Method.WITH_LABEL_SHIFT), "estimate_shift"),
        ((Method.SMOOTHED_LABEL_MAP, Method.TOMOTAX), "transported_label_map"),
        ((Method.PRODUCT_COMBINATION, Method.TOMOTAX), "fuse_cauchy"),
        ((Method.TOMOTAX, Method.NO_CAUCHY_FUSION), "fuse"),
    ],
)
def test_a_part_of_the_fusion_is_called_only_by_the_methods_that_use_it(
    task: FusionTask, monkeypatch: pytest.MonkeyPatch, methods: tuple[Method, Method], part: str
) -> None:
    unused_by, used_by = methods
    monkeypatch.setattr(units, part, _refuse)
    np.testing.assert_allclose(fuse_answers(task, unused_by).test.sum(axis=1), 1)
    with pytest.raises(AssertionError, match="a removed part"):
        fuse_answers(task, used_by)


def test_each_swap_changes_the_fused_answers(task: FusionTask) -> None:
    full = fuse_answers(task, Method.TOMOTAX).unlabeled
    for method in (Method.SMOOTHED_LABEL_MAP, Method.PRODUCT_COMBINATION):
        assert not np.allclose(fuse_answers(task, method).unlabeled, full)


@pytest.mark.parametrize(
    ("condition", "peers", "attack", "expected"),
    [
        ("standard", 4, None, "standard"),
        ("standard", 8, None, "8 peers"),
        ("full_rank", 6, None, "full_rank"),
        ("two_views_four_peers", 4, None, "two_views_four_peers"),
        ("skewed_mix", 4, None, "skewed_mix"),
        ("standard", 4, Attack.RANDOM_LABELS, "random labels, 2 of 4 peers"),
        ("standard", 12, Attack.TRIGGERED_MALWARE, "triggered malware, 2 of 12 peers"),
    ],
)
def test_every_condition_has_a_readable_name(
    condition: str, peers: int, attack: Attack | None, expected: str
) -> None:
    layout = standard_layout().model_copy(
        update={"condition": ConditionName(condition), "peers": SiteCount(peers)}
    )
    plan = None if attack is None else AttackPlan(kind=attack, dishonest=SiteCount(2))
    unit = WorkUnit(layout=layout, method=Method.TOMOTAX, attack=plan)
    assert unit.condition() == expected


@pytest.mark.parametrize("study", sorted(set(Study) - {Study.ROBUSTNESS}))
def test_a_study_covers_every_combination_it_names(study: Study) -> None:
    units, settings = study_units(study, None, None), study_config().studies[study]
    cells = sum(map(len, settings.conditions.values())) * len(settings.labels_per_class)
    assert len(units) == len(set(units)) == cells * 3 * len(settings.methods)
    assert {unit.layout.seed for unit in units} == {0, 1, 2}
    assert {Method.TOMOTAX, Method.NO_DEFENSE, Method.INFORMATIVE_WEIGHTS} <= set(settings.methods)


def test_the_detection_study_runs_on_every_dataset() -> None:
    assert set(study_config().studies[Study.DETECTION].conditions) == set(Dataset)


def test_the_label_shift_study_compares_the_requested_methods() -> None:
    assert set(study_config().studies[Study.LABEL_SHIFT].methods) >= {
        Method.WITH_LABEL_SHIFT,
        Method.STACKING,
        Method.STACKING_DISTILLED,
        Method.PRODUCT_OF_EXPERTS,
        Method.DECLARED_LABEL_MAPS,
    }


def test_the_condition_of_a_unit_names_its_sites() -> None:
    units = study_units(Study.TAXONOMIES, None, None)
    peers = {unit.condition(): unit.layout.peers for unit in units}
    assert peers == {
        "two_views": 2,
        "two_views_four_peers": 4,
        "standard": 4,
        "four_views_six_peers": 6,
        "full_rank": 6,
        "unbalanced": 4,
    }


def test_filters_narrow_the_study() -> None:
    layouts = study_layouts(Study.DETECTION, Dataset.TON_IOT, LabelCount(10))
    assert {layout.labels for layout in layouts} == {10}
    with pytest.raises(ConfigurationError, match="does not cover 7"):
        study_layouts(Study.DETECTION, None, LabelCount(7))
    change_study("studies", "prevalence", "conditions", value={})
    with pytest.raises(ConfigurationError, match="prevalence study does not cover ton_iot"):
        study_layouts(Study.PREVALENCE, Dataset.TON_IOT, None)


def test_every_method_gives_one_outcome_for_each_seed() -> None:
    write_hosts(60)
    shorten_study()
    outcomes = complete_units(
        study_units(Study.DETECTION, Dataset.TON_IOT, LabelCount(5)), Study.DETECTION
    )
    settings = study_config().studies[Study.DETECTION]
    assert [(outcome.seed, outcome.method) for outcome in outcomes] == [
        (seed, method) for seed in (0, 1) for method in settings.methods
    ]


def test_the_robustness_study_covers_every_cohort_and_attack() -> None:
    units = study_units(Study.ROBUSTNESS, Dataset.TON_IOT, None)
    conditions = {unit.condition() for unit in units}
    assert (
        len(units)
        == len(set(units))
        == len(conditions) * 3 * len(study_config().robustness.methods)
    )
    assert len(conditions) == 3 + 7 * len(Attack) - 3
    assert {"standard", "8 peers", "12 peers", "colluding peers, 5 of 12 peers"} <= conditions
    assert "colluding peers, 1 of 4 peers" not in conditions
    assert {unit.layout.labels for unit in units} == {10}


def test_a_dataset_without_cohorts_is_refused() -> None:
    change_study("robustness", "cohorts", value={})
    with pytest.raises(ConfigurationError, match="robustness study does not cover ton_iot"):
        study_units(Study.ROBUSTNESS, Dataset.TON_IOT, None)


def test_a_cohort_keeps_an_honest_peer() -> None:
    change_study("robustness", "cohorts", value={"ton_iot": [{"peers": 4, "dishonest": [4]}]})
    with pytest.raises(ConfigurationError, match="at least one honest peer"):
        study_units(Study.ROBUSTNESS, None, None)


def test_robustness_has_its_own_label_count() -> None:
    with pytest.raises(ConfigurationError, match="fixed label count"):
        study_units(Study.ROBUSTNESS, None, LabelCount(5))
