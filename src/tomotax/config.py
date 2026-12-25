from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Self

import yaml
from pydantic import ValidationError, model_validator

from tomotax.types import (
    ArtifactName,
    BatchSize,
    BinCount,
    CallCount,
    CategoryCount,
    ClassName,
    ClassWeight,
    ConfigurationError,
    Dataset,
    DirectoryName,
    EpochCount,
    FeatureCount,
    FeatureName,
    FileName,
    FlowCount,
    FoldCount,
    FrozenRecord,
    GradientLimit,
    GroupName,
    IntervalSeconds,
    IterationCount,
    LabelCount,
    LayerWidth,
    LeafCount,
    LearningRate,
    LogLoss,
    LogRatio,
    LogRetention,
    MarginLoss,
    Method,
    OriginName,
    PooledAnswers,
    PriorStrength,
    PriorWeight,
    Proximity,
    RateFactor,
    RegressionStrength,
    RoundCount,
    ScaledLimit,
    ScaledValue,
    ScaleLimit,
    Seed,
    Share,
    ShiftPenalty,
    SiteCount,
    SolverSteps,
    Temperature,
    TextEncoding,
    ThreadCount,
    Tolerance,
    TorchDevice,
    TreeRole,
    TreeRounds,
    UpdateFactor,
    ViewName,
    WeightDecay,
)


class RuntimeSettings(FrozenRecord):
    report_every_seconds: IntervalSeconds
    calls_logged_in_full: CallCount
    kept_run_logs: LogRetention
    cpu_threads: ThreadCount
    blas_threads: ThreadCount
    device: TorchDevice


class RecordingSettings(FrozenRecord):
    classes: tuple[ClassName, ...]
    flows_per_recording: FlowCount
    drawing_seed: Seed
    test_share: Share
    most_test_flows_per_class: FlowCount


class DatasetDescription(FrozenRecord):
    source: FileName
    flows: FlowCount
    measures: tuple[FeatureName, ...]
    categories: tuple[FeatureName, ...]
    benign: ClassName
    critical: tuple[ClassName, ...]
    peer_views: tuple[ViewName, ...]
    views: Mapping[ViewName, Mapping[GroupName, tuple[ClassName, ...]]]


class DatasetSettings(DatasetDescription):
    recordings: RecordingSettings | None
    peer_share: Share
    recipient_share: Share
    most_flows_per_class: FlowCount


class DeviceDatasetSettings(DatasetDescription):
    captures: Mapping[ClassName, FileName]
    recipients: tuple[OriginName, ...]
    partial_devices: Mapping[OriginName, ViewName]
    absent_classes: tuple[ClassName, ...]
    training_share: Share
    test_share: Share
    most_training_flows: FlowCount
    most_test_flows: FlowCount

    def classes_on(self, device: OriginName) -> tuple[ClassName, ...]:
        absent = self.absent_classes if device in self.partial_devices else ()
        return tuple(name for name in self.captures if name not in absent)

    @model_validator(mode="after")
    def periods_do_not_overlap(self) -> Self:
        if self.training_share + self.test_share > 1:
            raise ValueError("training_share and test_share overlap")
        return self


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


class RepresentationSettings(FrozenRecord):
    hidden_width: LayerWidth
    embedding_width: LayerWidth
    dropout: Share
    rounds: RoundCount
    head_epochs: EpochCount
    body_epochs: EpochCount
    batch_flows: BatchSize
    learning_rate: LearningRate
    final_rate_share: Share
    head_rate_factor: RateFactor
    recipient_decay: WeightDecay
    peer_decay: WeightDecay
    prior_strength: PriorStrength
    proximity: Proximity
    largest_gradient: GradientLimit
    head_scale: ScaleLimit
    smallest_head_scale: ScaleLimit
    largest_head_scale: ScaleLimit
    calibration_epochs: EpochCount
    calibration_rate_factor: RateFactor


class AggregationSettings(FrozenRecord):
    clipping_factor: RateFactor
    smallest_reference: RateFactor
    largest_reference: RateFactor
    gate_every_rounds: RoundCount
    largest_margin_loss: MarginLoss
    margin_spread: MarginLoss
    trust_memory: Share


class ProbeSettings(FrozenRecord):
    regression_strength: RegressionStrength
    regression_iterations: IterationCount
    most_folds: FoldCount
    lowest_temperature: Temperature
    highest_temperature: Temperature


class LocalPriorSettings(FrozenRecord):
    tree_shares: tuple[Share, ...]
    smallest_probability: Share


class StudentSettings(FrozenRecord):
    smallest_target: Share
    smallest_certainty: Share
    labeled_share: Share


class LabelMapSettings(FrozenRecord):
    transport_smoothing: Share
    transport_iterations: SolverSteps
    uniform_share: Share
    pooled_answers: PooledAnswers
    smallest_joint: Share
    smallest_entry: Share


class FusionSettings(FrozenRecord):
    prior_strengths: tuple[PriorWeight, ...]
    prior_smoothing: Share
    iterations: SolverSteps
    newton_steps: SolverSteps
    smallest_probability: Share


class LabelShiftSettings(FrozenRecord):
    penalty: ShiftPenalty
    smallest_gain: LogLoss
    largest_log_ratio: LogRatio
    iterations: SolverSteps


class DefenseSettings(FrozenRecord):
    smallest_weight: Share
    usual_share: Share
    smallest_limit: Share


class PeerModelSettings(FrozenRecord):
    tree_share: Share
    smallest_probability: Share


class StackingSettings(FrozenRecord):
    regression_strengths: tuple[RegressionStrength, ...]
    smallest_probability: Share


class CentralizedSettings(FrozenRecord):
    epochs: EpochCount
    batch_flows: FlowCount
    learning_rate: LearningRate
    weight_decay: WeightDecay
    smallest_class_weight: ClassWeight
    largest_class_weight: ClassWeight


class FedmtSettings(FrozenRecord):
    starting_epochs: EpochCount
    recipient_epochs: EpochCount
    peer_epochs: EpochCount
    batch_flows: FlowCount
    recipient_rate: LearningRate
    peer_rate: LearningRate
    weight_decay: WeightDecay
    recipient_share: Share
    confident_probability: Share
    smallest_count: Share
    smallest_probability: Share


class PoisoningSettings(FrozenRecord):
    update_factor: UpdateFactor
    trigger_features: FeatureCount
    trigger_value: ScaledValue
    triggered_share: Share


class DishonestAnswerSettings(FrozenRecord):
    region_share: Share
    confidence: Share
    push_steps: SolverSteps
    kept_weight: Share


class CohortSettings(FrozenRecord):
    peers: SiteCount
    dishonest: tuple[SiteCount, ...]

    @model_validator(mode="after")
    def one_peer_stays_honest(self) -> Self:
        if max(self.dishonest) >= self.peers:
            raise ValueError(f"{self.peers} peers need at least one honest peer")
        return self


class RobustnessSettings(FrozenRecord):
    labels_per_class: LabelCount
    methods: tuple[Method, ...]
    cohorts: Mapping[Dataset, tuple[CohortSettings, ...]]


class StudyConfig(FrozenRecord):
    datasets: Mapping[Dataset, DatasetSettings | DeviceDatasetSettings]
    sites: SiteSettings
    experiments: ExperimentSettings
    trees: Mapping[TreeRole, TreeSettings]
    compact_network: CompactNetworkSettings
    representation: RepresentationSettings
    aggregation: AggregationSettings
    probe: ProbeSettings
    local_prior: LocalPriorSettings
    student: StudentSettings
    label_maps: LabelMapSettings
    fusion: FusionSettings
    label_shift: LabelShiftSettings
    defense: DefenseSettings
    peer_models: PeerModelSettings
    stacking: StackingSettings
    centralized: CentralizedSettings
    fedmt: FedmtSettings
    poisoning: PoisoningSettings
    dishonest_answers: DishonestAnswerSettings
    robustness: RobustnessSettings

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


def recording_settings(dataset: Dataset) -> RecordingSettings:
    recordings = dataset_settings(dataset, DatasetSettings).recordings
    if recordings is None:
        raise ConfigurationError(f"{dataset} has no settings for recordings")
    return recordings


@cache
def runtime_settings() -> RuntimeSettings:
    return load_config(runtime_config_path(), RuntimeSettings)


def dataset_settings[Settings: DatasetDescription](
    dataset: Dataset, kind: type[Settings]
) -> Settings:
    found = study_config().datasets[dataset]
    if not isinstance(found, kind):
        raise ConfigurationError(f"{dataset} is not described by {kind.__name__}")
    return found
