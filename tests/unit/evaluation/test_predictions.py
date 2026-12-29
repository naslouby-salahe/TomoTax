import hashlib
from dataclasses import replace

import numpy as np
import pytest
from numpy.lib.npyio import NpzFile

from tests.support.outcomes import SAMPLE, outcome
from tomotax.evaluation.metrics import ClassRoles, RunOutcome, collect_evidence, measure_detection
from tomotax.evaluation.predictions import (
    ScoreTrace,
    load_scores,
    rank_curve,
    rank_grid,
    row_digest,
    store_scores,
)
from tomotax.paths import score_archive_path
from tomotax.runtime.storage import write_arrays
from tomotax.types import (
    ArrayName,
    ClassIndex,
    ClassName,
    CurveGridCount,
    DataIntegrityError,
    FileDigest,
    InvalidValueError,
    StoredArray,
)

UNIT = FileDigest("c" * 64)
NAMES = tuple(map(ClassName, ("normal", "backdoor", "other")))


def _trace() -> ScoreTrace:
    return ScoreTrace(
        sample=SAMPLE,
        names=NAMES,
        rows=np.array([11, 9, 15, 3, 18, 7]),
        classes=np.array([0, 1, 2, 0, 1, 2]),
        probabilities=np.array(
            [
                [0.8, 0.1, 0.1],
                [0.2, 0.7, 0.1],
                [0.2, 0.2, 0.6],
                [0.7, 0.2, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 0.2, 0.7],
            ]
        ),
    )


def _measured(trace: ScoreTrace) -> RunOutcome:
    evidence = collect_evidence(
        trace.probabilities, trace.classes, ClassRoles(ClassIndex(0), (ClassIndex(1),)), NAMES
    )
    reference = store_scores(UNIT, trace)
    return outcome(0, 0.5).model_copy(
        update={"score": reference, "evidence": evidence, "detection": measure_detection(evidence)}
    )


def test_scores_preserve_precision_and_order() -> None:
    trace = _trace()
    row = _measured(trace)
    assert row.score is not None
    loaded = load_scores(row.score, row)
    np.testing.assert_array_equal(loaded.probabilities, trace.probabilities)
    np.testing.assert_array_equal(loaded.classes, trace.classes)
    np.testing.assert_array_equal(loaded.rows, trace.rows)
    assert loaded.sample == trace.sample
    assert loaded.names == trace.names
    assert row.score.rows == row_digest(trace.rows)
    assert row.score.rows != row_digest(trace.rows[::-1])


def test_score_archive_byte_tampering_is_rejected() -> None:
    row = _measured(_trace())
    assert row.score is not None
    path = score_archive_path(row.score.content)
    with path.open("ab") as target:
        _ = target.write(b"edited")
    with pytest.raises(DataIntegrityError, match="digest differs"):
        load_scores(row.score, row)


def test_missing_score_archive_is_rejected() -> None:
    row = _measured(_trace())
    assert row.score is not None
    score_archive_path(row.score.content).unlink()
    with pytest.raises(DataIntegrityError, match="Cannot read score archive"):
        load_scores(row.score, row)


def test_wrong_unit_or_row_identity_is_rejected() -> None:
    row = _measured(_trace())
    assert row.score is not None
    wrong_unit = row.score.model_copy(update={"unit": FileDigest("d" * 64)})
    with pytest.raises(DataIntegrityError, match="identity or array types"):
        load_scores(wrong_unit, row)
    wrong_rows = row.score.model_copy(update={"rows": FileDigest("e" * 64)})
    with pytest.raises(DataIntegrityError, match="sample, rows or class order"):
        load_scores(wrong_rows, row)


def test_malformed_score_archive_is_rejected_even_with_matching_digest() -> None:
    row = _measured(_trace())
    assert row.score is not None
    content = b"not an archive"
    digest = FileDigest(hashlib.sha256(content).hexdigest())
    score_archive_path(digest).write_bytes(content)
    reference = row.score.model_copy(update={"content": digest})
    with pytest.raises(DataIntegrityError, match="Cannot decode score archive"):
        load_scores(reference, row)


def test_valid_but_mismatched_scores_are_rejected() -> None:
    trace = _trace()
    row = _measured(trace)
    changed = trace.probabilities.copy()
    changed[0] = [0.1, 0.8, 0.1]
    reference = store_scores(
        UNIT, ScoreTrace(trace.sample, trace.names, trace.rows, trace.classes, changed)
    )
    with pytest.raises(DataIntegrityError, match="Score evidence differs"):
        load_scores(reference, row)


def test_repeated_or_negative_score_rows_are_rejected() -> None:
    trace = _trace()
    for rows in (np.array([1, 1, 2, 3, 4, 5]), np.array([-1, 1, 2, 3, 4, 5])):
        with pytest.raises(DataIntegrityError, match="unique nonnegative"):
            store_scores(
                UNIT,
                ScoreTrace(trace.sample, trace.names, rows, trace.classes, trace.probabilities),
            )


def test_extended_precision_scores_are_not_silently_narrowed() -> None:
    if np.can_cast(np.dtype(np.longdouble), np.float64, casting="safe"):
        pytest.skip("The platform has no wider floating-point dtype")
    trace = _trace()
    extended = replace(trace, probabilities=trace.probabilities.astype(np.longdouble))
    with pytest.raises(DataIntegrityError, match="convert exactly to float64"):
        store_scores(UNIT, extended)


def test_archive_with_extended_precision_is_rejected_before_decoding() -> None:
    if np.can_cast(np.dtype(np.longdouble), np.float64, casting="safe"):
        pytest.skip("The platform has no wider floating-point dtype")
    row = _measured(_trace())
    assert row.score is not None
    path = score_archive_path(row.score.content)
    with path.open("rb") as source, NpzFile(source, allow_pickle=False) as archive:
        arrays: dict[ArrayName, StoredArray] = {
            ArrayName(name): archive[name] for name in archive.files
        }
    field = ArrayName("probabilities")
    arrays[field] = arrays[field].astype(np.longdouble)
    alternate = path.with_name("extended.npz")
    write_arrays(alternate, arrays)
    digest = FileDigest(hashlib.sha256(alternate.read_bytes()).hexdigest())
    _ = alternate.replace(score_archive_path(digest))
    reference = row.score.model_copy(update={"content": digest})
    with pytest.raises(DataIntegrityError, match="convert exactly to float64"):
        load_scores(reference, row)


def test_rank_curve_matches_known_binary_example_and_preserves_thresholds() -> None:
    trace = ScoreTrace(
        sample=SAMPLE,
        names=NAMES[:2],
        rows=np.arange(4),
        classes=np.array([0, 0, 1, 1]),
        probabilities=np.array([[0.9, 0.1], [0.6, 0.4], [0.65, 0.35], [0.2, 0.8]]),
    )
    curve = rank_curve(trace, (ClassIndex(1),))
    assert curve is not None
    assert curve.positives == curve.negatives == 2
    assert curve.roc_auc == pytest.approx(0.75)
    assert curve.average_precision == pytest.approx(5 / 6)
    assert len(curve.roc_thresholds) == len(curve.true_positive_rate)
    assert len(curve.precision_recall_thresholds) + 1 == len(curve.precision)
    assert np.isinf(curve.roc_thresholds.item(0))


def test_rank_curve_handles_absent_classes_and_invalid_targets() -> None:
    trace = _trace()
    assert rank_curve(replace(trace, classes=np.zeros(6, dtype=np.int64)), (ClassIndex(1),)) is None
    assert rank_curve(trace, tuple(map(ClassIndex, (0, 1, 2)))) is None
    for classes in ((), (ClassIndex(1), ClassIndex(1)), (ClassIndex(3),)):
        with pytest.raises(InvalidValueError, match="distinct prediction columns"):
            rank_curve(trace, classes)


def test_rank_curve_combines_class_scores_and_handles_ties() -> None:
    trace = ScoreTrace(
        sample=SAMPLE,
        names=NAMES,
        rows=np.arange(4),
        classes=np.array([0, 1, 0, 2]),
        probabilities=np.array(
            [[0.7, 0.1, 0.2], [0.7, 0.2, 0.1], [0.4, 0.3, 0.3], [0.2, 0.4, 0.4]]
        ),
    )
    curve = rank_curve(trace, (ClassIndex(1), ClassIndex(2)))
    assert curve is not None
    assert curve.roc_auc == pytest.approx(0.625)
    assert curve.average_precision == pytest.approx(0.75)


def test_rank_curve_matches_pair_counts_and_threshold_precision() -> None:
    random = np.random.default_rng(23)
    for _ in range(40):
        classes = random.integers(0, 2, size=30)
        classes[:2] = [0, 1]
        scores = random.integers(0, 8, size=30) / 7
        trace = ScoreTrace(
            SAMPLE,
            NAMES[:2],
            np.arange(30),
            classes,
            np.column_stack((1 - scores, scores)),
        )
        curve = rank_curve(trace, (ClassIndex(1),))
        assert curve is not None
        pairs = [(scores.item(i), classes.item(i)) for i in range(scores.size)]
        positive = [score for score, label in pairs if label == 1]
        negative = [score for score, label in pairs if label == 0]
        pair_auc = sum(
            (left > right) + 0.5 * (left == right) for left in positive for right in negative
        ) / (len(positive) * len(negative))
        average_precision = 0.0
        preceding_recall = 0.0
        for threshold in sorted({score for score, _ in pairs}, reverse=True):
            selected = [label for score, label in pairs if score >= threshold]
            hits = selected.count(1)
            recall = hits / len(positive)
            average_precision += (recall - preceding_recall) * hits / len(selected)
            preceding_recall = recall
        assert curve.roc_auc == pytest.approx(pair_auc)
        assert curve.average_precision == pytest.approx(average_precision)
        grid = rank_grid(curve, CurveGridCount(11))
        for index in range(len(grid.axis)):
            recall = grid.axis.item(index)
            expected = max(
                curve.precision.item(position)
                for position in range(len(curve.recall))
                if curve.recall.item(position) >= recall
            )
            assert grid.precision.item(index) == pytest.approx(expected)
