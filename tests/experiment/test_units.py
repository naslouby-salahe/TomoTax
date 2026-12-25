import numpy as np
import pytest

from tests.support.federations import shorten_study
from tests.support.layouts import standard_layout
from tests.support.raw_data import write_hosts
from tomotax.attacks.plans import AttackPlan
from tomotax.config import study_config
from tomotax.core.fusion import PeerView
from tomotax.datasets.sites import draw_sites
from tomotax.experiment import units
from tomotax.experiment.peer_methods import fuse_answers, prepare_fusion
from tomotax.experiment.units import (
    WorkUnit,
    fusion_rule,
    left_out_of_training,
    own_tree_shares,
    peer_tree_share,
    student_kind,
)
from tomotax.federation.recipient import FusionTask
from tomotax.types import (
    Attack,
    ClassRatios,
    ConditionName,
    Defense,
    LabelMap,
    Method,
    Probabilities,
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
    settings = study_config()
    assert peer_tree_share(Method.TOMOTAX) == settings.peer_models.tree_share
    assert own_tree_shares(Method.TOMOTAX) == settings.local_prior.tree_shares
    assert student_kind(Method.TOMOTAX) is StudentKind.TREES
    assert fusion_rule(Method.TOMOTAX).defense is Defense.WEIGHTS_AND_CHECK


def test_the_product_from_peer_trees_gets_the_same_change_as_the_joint_removal() -> None:
    product, joint = Method.PRODUCT_FROM_PEER_TREES, Method.NO_GATE_OR_PEER_HEADS
    assert left_out_of_training(product) is left_out_of_training(joint) is not None
    assert peer_tree_share(product) == peer_tree_share(joint) == 1
    assert fusion_rule(product) == fusion_rule(Method.PRODUCT_OF_EXPERTS)


def test_component_variants_change_one_part_except_the_joint_removal() -> None:
    def parts(method: Method) -> tuple[object, ...]:
        rule = fusion_rule(method)
        return (
            left_out_of_training(method),
            peer_tree_share(method),
            own_tree_shares(method),
            (student_kind(method), method is Method.NETWORK_STUDENT),
            rule.combine,
            rule.read_map,
            rule.estimate_shift,
            rule.defense,
        )

    full = parts(Method.TOMOTAX)
    expected = {Method.TOMOTAX: 0, Method.NO_GATE_OR_PEER_HEADS: 2}
    for method in study_config().studies[Study.COMPONENTS].methods:
        changed = [one != other for one, other in zip(full, parts(method), strict=True)]
        assert sum(changed) == expected.get(method, 1), method


@pytest.mark.parametrize(
    ("method", "part"),
    [
        (Method.NO_LABEL_SHIFT, "estimate_shift"),
        (Method.SMOOTHED_LABEL_MAP, "transported_label_map"),
        (Method.PRODUCT_COMBINATION, "fuse"),
    ],
)
def test_a_removed_part_of_the_fusion_is_never_called(
    task: FusionTask, monkeypatch: pytest.MonkeyPatch, method: Method, part: str
) -> None:
    monkeypatch.setattr(units, part, _refuse)
    np.testing.assert_allclose(fuse_answers(task, method).test.sum(axis=1), 1)
    with pytest.raises(AssertionError, match="a removed part"):
        fuse_answers(task, Method.TOMOTAX)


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
