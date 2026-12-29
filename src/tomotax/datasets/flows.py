from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tomotax.config import study_config
from tomotax.types import (
    CategoryCodes,
    CategoryName,
    ClassName,
    ClassVector,
    FeatureName,
    FeatureTotals,
    FlowCount,
    FlowIdentity,
    FlowMatrix,
    FrozenRecord,
    InvalidValueError,
    ItemCount,
    Kibibytes,
    MeasureMatrix,
    OriginName,
    OriginVector,
    RowIndices,
    StoredArray,
    Unit,
    ValueCounts,
)


class CategoryColumn(FrozenRecord):
    name: FeatureName
    values: tuple[CategoryName, ...]


class FlowNames(FrozenRecord):
    measures: tuple[FeatureName, ...]
    categories: tuple[CategoryColumn, ...]
    classes: tuple[ClassName, ...]
    origins: tuple[OriginName, ...]


@dataclass(frozen=True, slots=True)
class FlowTable:
    names: FlowNames
    measures: MeasureMatrix
    categories: CategoryCodes
    classes: ClassVector
    origins: OriginVector


@dataclass(frozen=True, slots=True)
class NumberedNames:
    names: tuple[CategoryName, ...]
    numbers: ClassVector


def compress(measures: StoredArray) -> MeasureMatrix:
    finite = np.nan_to_num(measures.astype(np.float64), nan=0, posinf=0, neginf=0)
    return (np.sign(finite) * np.log1p(np.abs(finite))).astype(np.float32)


def number_names(texts: StoredArray) -> NumberedNames:
    found, numbers = np.unique(np.asarray(texts, dtype=np.str_), return_inverse=True)
    names = tuple(CategoryName(f"{found[index]}") for index in range(len(found)))
    return NumberedNames(names, numbers.astype(np.int64))


def identify_rows(cells: StoredArray) -> FlowIdentity:
    rows = np.ascontiguousarray(cells)
    keys: StoredArray = rows.view(np.dtype(f"V{rows.strides[0]}")).ravel()
    return np.unique(keys, return_inverse=True)[1].astype(np.int64)


@dataclass(frozen=True, slots=True)
class SiteSummary:
    flows: FlowCount
    mean: FeatureTotals
    centred_squares: FeatureTotals
    value_counts: tuple[ValueCounts, ...]


@dataclass(frozen=True, slots=True)
class Scaler:
    centre: FeatureTotals
    spread: FeatureTotals
    kept_values: tuple[RowIndices, ...]

    def apply(self, table: FlowTable, rows: RowIndices) -> FlowMatrix:
        limits = study_config().sites
        indicators = [
            table.categories[rows, column, None] == kept
            for column, kept in enumerate(self.kept_values)
        ]
        raw = np.concatenate([table.measures[rows], *indicators], axis=1, dtype=np.float64)
        varied = self.spread > limits.smallest_spread
        scaled = (raw[:, varied] - self.centre[varied]) / self.spread[varied]
        excess = np.maximum(np.abs(scaled) - limits.largest_linear_value, 0)
        return (scaled - np.sign(scaled) * (excess - np.log1p(excess))).astype(np.float32)


def summarize_site(table: FlowTable, rows: RowIndices) -> SiteSummary:
    measures = table.measures[rows].astype(np.float64)
    mean = measures.sum(axis=0) / max(len(rows), 1)
    measures -= mean
    _ = np.square(measures, out=measures)
    codes = table.categories[rows]
    return SiteSummary(
        flows=FlowCount(len(rows)),
        mean=mean,
        centred_squares=measures.sum(axis=0),
        value_counts=tuple(
            np.bincount(np.asarray(codes[:, column], dtype=np.int64), minlength=len(names.values))
            for column, names in enumerate(table.names.categories)
        ),
    )


def _kept(counts: ValueCounts) -> RowIndices:
    ranked = np.argsort(-counts, kind="stable")[: study_config().sites.categories_kept]
    return ranked[counts[ranked] > 0]


class CategoryCoverage(FrozenRecord):
    retained_locally: ItemCount
    displaced: ItemCount


def category_coverage(recipient: SiteSummary, shared: Scaler) -> CategoryCoverage:
    retained = displaced = 0
    for counts, common in zip(recipient.value_counts, shared.kept_values, strict=True):
        local = _kept(counts)
        retained += counts[local].sum().item()
        missing = local[~np.isin(local, common)]
        displaced += counts[missing].sum().item()
    return CategoryCoverage(retained_locally=ItemCount(retained), displaced=ItemCount(displaced))


def combine_summaries(summaries: Sequence[SiteSummary]) -> Scaler:
    flows = sum(summary.flows for summary in summaries)
    if not flows:
        raise InvalidValueError("Scaling requires at least one training row")
    counts = [sum(site) for site in zip(*(each.value_counts for each in summaries), strict=True)]
    kept: list[RowIndices] = []
    shares: list[FeatureTotals] = []
    for count in counts:
        found = np.asarray(count, dtype=np.int64)
        kept.append(_kept(found))
        shares.append(found[kept[-1]] / flows)
    centre = np.sum([site.flows * site.mean for site in summaries], axis=0) / flows
    deviations = [
        site.centred_squares + site.flows * np.square(site.mean - centre) for site in summaries
    ]
    variance = np.sum(deviations, axis=0) / flows
    means = np.concatenate([centre, *shares])
    variances = np.concatenate([variance, *(p * (1 - p) for p in shares)])
    return Scaler(means, np.sqrt(variances), tuple(kept))


def scaling_traffic(peers: Sequence[SiteSummary], scaler: Scaler) -> Kibibytes:
    uploaded = sum(
        np.dtype(np.int64).itemsize
        + site.mean.nbytes
        + site.centred_squares.nbytes
        + sum(counts.nbytes for counts in site.value_counts)
        for site in peers
    )
    reply = (
        scaler.centre.nbytes
        + scaler.spread.nbytes
        + sum(values.nbytes for values in scaler.kept_values)
    )
    return Kibibytes((uploaded + len(peers) * reply) / Unit.BYTES_PER_KIBIBYTE)
