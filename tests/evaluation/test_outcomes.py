from tests.support.outcomes import outcome
from tomotax.evaluation.outcomes import measured
from tomotax.types import Measure


def test_every_measure_is_reported() -> None:
    values = measured(outcome(0, 0.5))
    assert set(values) == set(Measure)
    assert values[Measure.MACRO_F1] == 0.5
    assert values[Measure.BENIGN_FALSE_POSITIVE_RATE] == 0.1
    assert values[Measure.CRITICAL_CALLED_BENIGN] == 0.02
    assert values[Measure.EXCHANGED_KIBIBYTES] == 12
