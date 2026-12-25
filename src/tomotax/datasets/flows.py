from dataclasses import dataclass

import numpy as np

from tomotax.types import (
    CategoryCodes,
    CategoryName,
    ClassName,
    ClassVector,
    FeatureName,
    FlowIdentity,
    FrozenRecord,
    MeasureMatrix,
    OriginName,
    OriginVector,
    StoredArray,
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
