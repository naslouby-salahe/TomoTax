from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Self

import yaml
from pydantic import ValidationError, model_validator

from tomotax.types import (
    ArtifactName,
    BinCount,
    CallCount,
    CategoryCount,
    ClassName,
    ConfigurationError,
    Dataset,
    DirectoryName,
    EpochCount,
    FeatureName,
    FileName,
    FlowCount,
    FrozenRecord,
    GroupName,
    IntervalSeconds,
    LabelCount,
    LayerWidth,
    LeafCount,
    LearningRate,
    LogRetention,
    ScaledLimit,
    Seed,
    Share,
    TextEncoding,
    ThreadCount,
    Tolerance,
    TorchDevice,
    TreeRole,
    TreeRounds,
    ViewName,
    WeightDecay,
)


class RuntimeSettings(FrozenRecord):
    report_every_seconds: IntervalSeconds
    calls_logged_in_full: CallCount
    kept_run_logs: LogRetention
    tree_threads: ThreadCount
    device: TorchDevice


class DatasetSettings(FrozenRecord):
    source: FileName
    flows: FlowCount
    measures: tuple[FeatureName, ...]
    categories: tuple[FeatureName, ...]
    benign: ClassName
    critical: tuple[ClassName, ...]
    peer_share: Share
    recipient_share: Share
    most_flows_per_class: FlowCount
    peer_views: tuple[ViewName, ...]
    views: Mapping[ViewName, Mapping[GroupName, tuple[ClassName, ...]]]


class SiteSettings(FrozenRecord):
    largest_peer: FlowCount
    most_unlabeled_flows: FlowCount
    categories_kept: CategoryCount
    smallest_spread: Tolerance
    largest_scaled_value: ScaledLimit
    rank_tolerance: Tolerance


class ExperimentSettings(FrozenRecord):
    development_seeds: tuple[Seed, ...]
    labels_per_class: tuple[LabelCount, ...]
    confidence_bins: BinCount


class TreeSettings(FrozenRecord):
    rounds: TreeRounds
    learning_rate: LearningRate
    leaves: LeafCount
    smallest_leaf: FlowCount
    column_share: Share


class CompactNetworkSettings(FrozenRecord):
    width: LayerWidth
    dropout: Share
    epochs: EpochCount
    learning_rate: LearningRate
    weight_decay: WeightDecay


class StudyConfig(FrozenRecord):
    datasets: Mapping[Dataset, DatasetSettings]
    sites: SiteSettings
    experiments: ExperimentSettings
    trees: Mapping[TreeRole, TreeSettings]
    compact_network: CompactNetworkSettings

    @model_validator(mode="after")
    def every_dataset_is_described(self) -> Self:
        missing = sorted(set(Dataset) - set(self.datasets))
        if missing:
            raise ValueError(f"datasets lacks {missing}")
        return self


def load_config[Record: FrozenRecord](path: Path, model: type[Record]) -> Record:
    try:
        text = path.read_text(encoding=TextEncoding.UTF8)
        return model.model_validate(yaml.safe_load(text))
    except (OSError, yaml.YAMLError, ValidationError) as error:
        raise ConfigurationError(f"Invalid configuration {path}: {error}") from error


def study_config_path() -> Path:
    return Path(DirectoryName.CONFIGS) / ArtifactName.STUDY_CONFIG


def runtime_config_path() -> Path:
    return Path(DirectoryName.CONFIGS) / ArtifactName.RUNTIME_CONFIG


@cache
def study_config() -> StudyConfig:
    return load_config(study_config_path(), StudyConfig)


@cache
def runtime_settings() -> RuntimeSettings:
    return load_config(runtime_config_path(), RuntimeSettings)
