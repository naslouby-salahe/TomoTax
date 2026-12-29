import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile

from tomotax.evaluation.metrics import (
    ClassRoles,
    RunOutcome,
    collect_evidence,
    validate_predictions,
)
from tomotax.paths import partial_path, score_archive_path
from tomotax.runtime.logs import step
from tomotax.runtime.storage import file_digest, write_arrays
from tomotax.types import (
    ArrayName,
    ClassIndex,
    ClassName,
    ClassVector,
    CurveGridCount,
    DataIntegrityError,
    FileDigest,
    FlowCount,
    InvalidValueError,
    MeasureVector,
    Probabilities,
    RowIndices,
    SampleIdentity,
    ScoreField,
    ScoreReference,
    Share,
    StoredArray,
)


@dataclass(frozen=True, slots=True)
class ScoreTrace:
    sample: SampleIdentity
    names: tuple[ClassName, ...]
    rows: RowIndices
    classes: ClassVector
    probabilities: Probabilities


@dataclass(frozen=True, slots=True)
class RankCurve:
    positives: FlowCount
    negatives: FlowCount
    false_positive_rate: MeasureVector
    true_positive_rate: MeasureVector
    roc_thresholds: MeasureVector
    precision: MeasureVector
    recall: MeasureVector
    precision_recall_thresholds: MeasureVector
    roc_auc: Share
    average_precision: Share


@dataclass(frozen=True, slots=True)
class RankGrid:
    axis: MeasureVector
    roc: MeasureVector
    precision: MeasureVector


def rank_grid(curve: RankCurve, points: CurveGridCount) -> RankGrid:
    axis = np.linspace(0, 1, points)
    roc = np.interp(axis, curve.false_positive_rate, curve.true_positive_rate)
    envelope = np.maximum.accumulate(curve.precision)[::-1]
    places = np.searchsorted(curve.recall[::-1], axis, side="left")
    return RankGrid(axis, roc, envelope[places])


@step
def rank_curve(trace: ScoreTrace, positive_classes: tuple[ClassIndex, ...]) -> RankCurve | None:
    from sklearn.metrics import precision_recall_curve
    from sklearn.metrics import roc_curve as calculate_roc_curve

    _validate_trace(trace)
    if (
        not positive_classes
        or len(set(positive_classes)) != len(positive_classes)
        or min(positive_classes) < 0
        or max(positive_classes) >= len(trace.names)
    ):
        raise InvalidValueError("Positive classes must be distinct prediction columns")
    truth = np.isin(trace.classes, positive_classes)
    positives = FlowCount(truth.sum().item())
    negatives = FlowCount(len(truth) - positives)
    if not positives or not negatives:
        return None
    scores = trace.probabilities[:, positive_classes].sum(axis=1)
    false_positive, true_positive, roc_thresholds = calculate_roc_curve(
        truth, scores, drop_intermediate=False
    )
    precision, recall, pr_thresholds = precision_recall_curve(truth, scores)
    return RankCurve(
        positives=positives,
        negatives=negatives,
        false_positive_rate=np.asarray(false_positive, dtype=np.float64),
        true_positive_rate=np.asarray(true_positive, dtype=np.float64),
        roc_thresholds=np.asarray(roc_thresholds, dtype=np.float64),
        precision=np.asarray(precision, dtype=np.float64),
        recall=np.asarray(recall, dtype=np.float64),
        precision_recall_thresholds=np.asarray(pr_thresholds, dtype=np.float64),
        roc_auc=Share(np.trapezoid(true_positive, false_positive).item()),
        average_precision=Share((-np.sum(np.diff(recall) * precision[:-1])).item()),
    )


def _arrays(unit: FileDigest, trace: ScoreTrace) -> dict[ArrayName, StoredArray]:
    return {
        ArrayName(ScoreField.UNIT): np.array(unit),
        ArrayName(ScoreField.SAMPLE): np.array((trace.sample.data, trace.sample.partition)),
        ArrayName(ScoreField.NAMES): np.array(trace.names),
        ArrayName(ScoreField.ROWS): trace.rows,
        ArrayName(ScoreField.CLASSES): trace.classes,
        ArrayName(ScoreField.PROBABILITIES): trace.probabilities,
    }


def _require_exact_score_dtype(values: StoredArray) -> None:
    if not np.issubdtype(values.dtype, np.floating) or not np.can_cast(
        values.dtype, np.float64, casting="safe"
    ):
        raise DataIntegrityError("Score probabilities must convert exactly to float64")


def _validate_trace(trace: ScoreTrace) -> None:
    if (
        trace.rows.ndim != 1
        or not np.issubdtype(trace.rows.dtype, np.integer)
        or len(trace.rows) != len(trace.classes)
        or np.any(trace.rows < 0)
        or len(np.unique(trace.rows)) != len(trace.rows)
    ):
        raise DataIntegrityError(
            "Score rows must be unique nonnegative indices aligned with labels"
        )
    _require_exact_score_dtype(trace.probabilities)
    try:
        size = validate_predictions(trace.probabilities, trace.classes)
    except (InvalidValueError, TypeError) as error:
        raise DataIntegrityError("Invalid score probabilities or classes") from error
    if len(trace.names) != size or len(set(trace.names)) != size:
        raise DataIntegrityError("Score class names must be unique and match probability columns")


def row_digest(rows: RowIndices) -> FileDigest:
    digest = hashlib.sha256()
    digest.update(np.asarray([len(rows)], dtype="<u8").tobytes())
    digest.update(np.asarray(rows, dtype="<u8").tobytes())
    return FileDigest(digest.hexdigest())


@step
def store_scores(unit: FileDigest, trace: ScoreTrace) -> ScoreReference:
    _validate_trace(trace)
    stage = partial_path(score_archive_path(unit))
    try:
        write_arrays(stage, _arrays(unit, trace))
        content = file_digest(stage)
        _ = stage.replace(score_archive_path(content))
        return ScoreReference(unit=unit, content=content, rows=row_digest(trace.rows))
    finally:
        stage.unlink(missing_ok=True)


def _read_arrays(source: BytesIO) -> dict[ArrayName, StoredArray]:
    with NpzFile(source, allow_pickle=False) as archive:
        if set(archive.files) != set(ScoreField):
            raise DataIntegrityError("Invalid score archive fields")
        return {ArrayName(name): archive[name] for name in archive.files}


def _decode(reference: ScoreReference, arrays: Mapping[ArrayName, StoredArray]) -> ScoreTrace:
    sample = np.asarray(arrays[ArrayName(ScoreField.SAMPLE)], dtype=np.str_)
    unit = np.asarray(arrays[ArrayName(ScoreField.UNIT)], dtype=np.str_)
    names = np.asarray(arrays[ArrayName(ScoreField.NAMES)], dtype=np.str_)
    rows = arrays[ArrayName(ScoreField.ROWS)]
    classes = arrays[ArrayName(ScoreField.CLASSES)]
    probabilities = arrays[ArrayName(ScoreField.PROBABILITIES)]
    if (
        unit.ndim != 0
        or unit.item() != reference.unit
        or sample.shape != (2,)
        or names.ndim != 1
        or not np.issubdtype(rows.dtype, np.integer)
        or not np.issubdtype(classes.dtype, np.integer)
    ):
        raise DataIntegrityError("Invalid score archive identity or array types")
    _require_exact_score_dtype(probabilities)
    try:
        found = SampleIdentity(
            data=FileDigest(sample.item(0)), partition=FileDigest(sample.item(1))
        )
    except ValueError as error:
        raise DataIntegrityError("Invalid score sample identity") from error
    return ScoreTrace(
        sample=found,
        names=tuple(ClassName(names.item(index)) for index in range(names.size)),
        rows=np.asarray(rows, dtype=np.int64),
        classes=np.asarray(classes, dtype=np.int64),
        probabilities=np.asarray(probabilities, dtype=np.float64),
    )


def _check_evidence(trace: ScoreTrace, reference: ScoreReference, outcome: RunOutcome) -> None:
    _validate_trace(trace)
    if (
        trace.sample != outcome.sample
        or trace.names != outcome.evidence.classes
        or row_digest(trace.rows) != reference.rows
    ):
        raise DataIntegrityError("Score sample, rows or class order differs from the outcome")
    roles = ClassRoles(outcome.evidence.benign, outcome.evidence.critical)
    try:
        evidence = collect_evidence(trace.probabilities, trace.classes, roles, trace.names)
    except InvalidValueError as error:
        raise DataIntegrityError("Invalid score evidence") from error
    if evidence != outcome.evidence:
        raise DataIntegrityError("Score evidence differs from the outcome")


@step
def load_scores(reference: ScoreReference, outcome: RunOutcome) -> ScoreTrace:
    path = score_archive_path(reference.content)
    try:
        content = path.read_bytes()
    except OSError as error:
        raise DataIntegrityError(f"Cannot read score archive {path}") from error
    if hashlib.sha256(content).hexdigest() != reference.content:
        raise DataIntegrityError(f"Score archive digest differs: {path}")
    try:
        arrays = _read_arrays(BytesIO(content))
        trace = _decode(reference, arrays)
    except (ValueError, EOFError, BadZipFile) as error:
        raise DataIntegrityError(f"Cannot decode score archive {path}") from error
    _check_evidence(trace, reference, outcome)
    return trace
