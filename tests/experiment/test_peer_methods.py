import numpy as np
import pytest

from tests.support.federations import shorten_study
from tests.support.raw_data import write_hosts
from tomotax.attacks.plans import AttackPlan
from tomotax.datasets.sites import SiteLayout, draw_sites
from tomotax.experiment.peer_methods import WorkUnit, predict_with_peers
from tomotax.types import Attack, Dataset, LabelCount, Method, Seed, SiteCount


def test_the_teacher_and_its_student_answer_alike_and_cost_the_same() -> None:
    write_hosts(60)
    shorten_study()
    layout = SiteLayout(
        dataset=Dataset.TON_IOT, labels=LabelCount(5), seed=Seed(0), peers=SiteCount(4)
    )
    draw = draw_sites(layout)
    teacher, student = (
        predict_with_peers(WorkUnit(layout=layout, method=method, attack=None), draw)
        for method in (Method.TOMOTAX_TEACHER, Method.TOMOTAX)
    )
    assert teacher.exchanged == student.exchanged > 0
    agreement = np.equal(teacher.probabilities.argmax(axis=1), student.probabilities.argmax(axis=1))
    assert np.mean(agreement) > 0.6


@pytest.mark.parametrize(
    ("peers", "attack", "expected"),
    [
        (4, None, "standard"),
        (8, None, "8 peers"),
        (4, Attack.RANDOM_LABELS, "random labels, 2 of 4 peers"),
        (12, Attack.TRIGGERED_MALWARE, "triggered malware, 2 of 12 peers"),
    ],
)
def test_every_condition_has_a_readable_name(
    peers: int, attack: Attack | None, expected: str
) -> None:
    layout = SiteLayout(
        dataset=Dataset.TON_IOT, labels=LabelCount(5), seed=Seed(0), peers=SiteCount(peers)
    )
    plan = None if attack is None else AttackPlan(kind=attack, dishonest=SiteCount(2))
    unit = WorkUnit(layout=layout, method=Method.TOMOTAX, attack=plan)
    assert unit.condition() == expected
