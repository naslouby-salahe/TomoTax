from tests.support.outcomes import outcome
from tomotax.evaluation.outcomes import attacked_cohort, measured
from tomotax.types import ConditionName, Measure


def test_every_measure_is_reported() -> None:
    values = measured(outcome(0, 0.5))
    assert set(values) == set(Measure)
    assert values[Measure.MACRO_F1] == 0.5
    assert values[Measure.BENIGN_FALSE_POSITIVE_RATE] == 0.1
    assert values[Measure.CRITICAL_CALLED_BENIGN] == 0.02
    assert values[Measure.EXCHANGED_KIBIBYTES] == 12


def test_the_dishonest_share_is_read_from_the_condition() -> None:
    cohort = attacked_cohort(ConditionName("random labels, 2 of 8 peers"))
    assert cohort is not None
    assert (cohort.attack, cohort.dishonest, cohort.peers) == ("random labels", 2, 8)
    assert cohort.dishonest_share() == 0.25
    assert attacked_cohort(ConditionName("8 peers")) is None
