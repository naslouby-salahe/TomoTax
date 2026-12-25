import numpy as np

from tests.support.federations import shorten_study
from tests.support.raw_data import write_hosts
from tomotax.datasets.sites import SiteLayout, draw_sites
from tomotax.experiment.peer_methods import WorkUnit, predict_with_peers
from tomotax.types import Dataset, LabelCount, Method, Seed


def test_the_teacher_and_its_student_answer_alike_and_cost_the_same() -> None:
    write_hosts(60)
    shorten_study()
    layout = SiteLayout(dataset=Dataset.TON_IOT, labels=LabelCount(5), seed=Seed(0))
    draw = draw_sites(layout)
    teacher, student = (
        predict_with_peers(WorkUnit(layout=layout, method=method), draw)
        for method in (Method.TOMOTAX_TEACHER, Method.TOMOTAX)
    )
    assert teacher.exchanged == student.exchanged > 0
    agreement = np.equal(teacher.probabilities.argmax(axis=1), student.probabilities.argmax(axis=1))
    assert np.mean(agreement) > 0.6
