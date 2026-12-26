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
    CauchyScale,
    CellCount,
    ClassName,
    ClassWeight,
    Concentration,
    Condition,
    ConditionName,
    ConfigurationError,
    Dataset,
    DenominatorFloor,
    DirectoryName,
    DisplayText,
    EpochCount,
    FeatureCount,
    FeatureName,
    FigureColor,
    FigureLength,
    FileName,
    FlowCount,
    FoldCount,
    FrozenRecord,
    GradientLimit,
    GroupCount,
    GroupName,
    IntervalSeconds,
    IterationCount,
    LabelCount,
    LayerWidth,
    LeafCount,
    LearningRate,
    LineStyle,
    LogLoss,
    LogRatio,
    LogRetention,
    MarginLoss,
    MarkerShape,
    MarkerTurn,
    Measure,
    MemoryLimitGibibytes,
    Method,
    OriginName,
    PanelCount,
    PooledAnswers,
    PriorStrength,
    PriorWeight,
    Probability,
    Proximity,
    RateFactor,
    RegressionStrength,
    ResampleCount,
    RoundCount,
    SampleCutoff,
    ScaledLimit,
    ScaledValue,
    ScaleLimit,
    ScorePoints,
    Seed,
    SeedGroup,
    Share,
    ShiftPenalty,
    SiteCount,
    SolverSteps,
    Study,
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
    WorkerCount,
)


class MethodStyle(FrozenRecord):
    label: DisplayText
    color: FigureColor
    marker: MarkerShape
    line: LineStyle
    turn: MarkerTurn


class FigureSettings(FrozenRecord):
    text_width: FigureLength
    column_width: FigureLength
    panel_height: FigureLength
    row_height: FigureLength
    panel_gap: FigureLength
    shared_gap: FigureLength
    panel_drop: FigureLength
    tick_room: FigureLength
    name_room: FigureLength
    legend_gap: FigureLength
    label_drop: FigureLength
    name_step: FigureLength
    legend_space: FigureLength
    title_drop: FigureLength
    font_size: FigureLength
    line_spacing: FigureLength
    line_width: FigureLength
    marker_size: FigureLength
    ink: FigureColor
    grid: FigureColor
    gain: FigureColor
    loss: FigureColor
    neutral: FigureColor
    shade_share: Share
    full_shade_points: ScorePoints
    panels_per_row: PanelCount
    legend_columns: PanelCount
    narrow_panels: PanelCount
    row_spread: Share
    panel_margin: Share
    axis_width: FigureLength


class PresentationSettings(FrozenRecord):
    figures: FigureSettings
    datasets: Mapping[Dataset, DisplayText]
    measures: Mapping[Measure, DisplayText]
    methods: Mapping[Method, MethodStyle]
    other_method: MethodStyle
    accuracy_methods: tuple[Method, ...]
    condition_methods: tuple[Method, ...]


class RuntimeSettings(FrozenRecord):
    report_every_seconds: IntervalSeconds
    calls_logged_in_full: CallCount
    kept_run_logs: LogRetention
    largest_cache_gib: MemoryLimitGibibytes
    cpu_threads: ThreadCount
    blas_threads: ThreadCount
    workers: WorkerCount
    worker_memory_gib: MemoryLimitGibibytes
    device: TorchDevice
    presentation: PresentationSettings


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
    largest_linear_value: ScaledLimit
    rank_tolerance: Tolerance
    fewest_groups: GroupCount
    fewest_peer_flows: FlowCount
    most_draws: IterationCount
    fewest_attack_flows: FlowCount


class ExperimentSettings(FrozenRecord):
    seed_group: SeedGroup
    seeds: Mapping[SeedGroup, tuple[Seed, ...]]
    labels_per_class: tuple[LabelCount, ...]
    confidence_bins: BinCount

    @model_validator(mode="after")
    def every_seed_has_one_group(self) -> Self:
        listed = [seed for group in self.seeds.values() for seed in group]
        if set(self.seeds) != set(SeedGroup) or not all(self.seeds.values()):
            raise ValueError("Every group of seeds needs at least one seed")
        if len(listed) != len(set(listed)):
            raise ValueError("A seed is listed twice")
        return self

    def chosen_seeds(self) -> tuple[Seed, ...]:
        return self.seeds[self.seed_group]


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
    adapted_share: Share
    smallest_probability: Share


class StudentSettings(FrozenRecord):
    specialist_trees: TreeRounds
    specialist_seed: Seed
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
    refinement_steps: SolverSteps
    anchor_weight: PriorWeight
    refinement_smoothing: Share
    smallest_certainty: Share
    refinement_shares: tuple[Share, ...]
    refinement_margin: Tolerance


class FusionSettings(FrozenRecord):
    prior_strengths: tuple[PriorWeight, ...]
    prior_smoothing: Share
    cauchy_scale: CauchyScale
    iterations: SolverSteps
    newton_steps: SolverSteps
    smallest_probability: Share
    smallest_denominator: DenominatorFloor


class LabelShiftSettings(FrozenRecord):
    penalty: ShiftPenalty
    smallest_gain: LogLoss
    largest_log_ratio: LogRatio
    iterations: SolverSteps


class DefenseSettings(FrozenRecord):
    smallest_weight: Share
    usual_share: Share
    small_sample_cutoff: SampleCutoff
    small_sample_share: Share
    smallest_limit: Share
    smallest_spread: DenominatorFloor


class PeerModelSettings(FrozenRecord):
    blended_tree_share: Share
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
    labels_per_class: tuple[LabelCount, ...]
    methods: tuple[Method, ...]
    cohorts: Mapping[Dataset, tuple[CohortSettings, ...]]


class StatisticsSettings(FrozenRecord):
    confidence: Share
    significance: Probability
    resamples: ResampleCount
    resampling_seed: Seed
    most_exact_cells: CellCount
    tie_tolerance: Tolerance
    largest_clean_cost: Share


class DeploymentSettings(FrozenRecord):
    warm_up_flows: FlowCount
    timed_flows: FlowCount


class PriorCorrectionSettings(FrozenRecord):
    iterations: SolverSteps
    smallest_share: Share
    largest_change: Tolerance


class NetworkStudentSettings(FrozenRecord):
    epochs: EpochCount
    batch_flows: FlowCount
    learning_rate: LearningRate
    weight_decay: WeightDecay


class RecoverySettings(FrozenRecord):
    largest_gap: Share
    feasibility: Tolerance


class Taxonomy(FrozenRecord):
    views: tuple[ViewName, ...]
    peers: SiteCount


class ConditionSettings(FrozenRecord):
    taxonomies: Mapping[ConditionName, Mapping[Dataset, Taxonomy]]
    concentrations: Mapping[ConditionName, Concentration]
    benign_shares: Mapping[ConditionName, Share]


class StudySettings(FrozenRecord):
    conditions: Mapping[Dataset, tuple[ConditionName, ...]]
    labels_per_class: tuple[LabelCount, ...]
    methods: tuple[Method, ...]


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
    statistics: StatisticsSettings
    deployment: DeploymentSettings
    network_student: NetworkStudentSettings
    prior_correction: PriorCorrectionSettings
    recovery: RecoverySettings
    conditions: ConditionSettings
    studies: Mapping[Study, StudySettings]

    @model_validator(mode="after")
    def every_dataset_is_described(self) -> Self:
        missing = sorted(set(Dataset) - set(self.datasets))
        if missing:
            raise ValueError(f"datasets lacks {missing}")
        return self

    def known_conditions(self, dataset: Dataset) -> frozenset[ConditionName]:
        found = {name for name, views in self.conditions.taxonomies.items() if dataset in views}
        found.add(ConditionName(Condition.STANDARD))
        if isinstance(self.datasets[dataset], DatasetSettings):
            found.update(self.conditions.concentrations, self.conditions.benign_shares)
        return frozenset(found)

    @model_validator(mode="after")
    def every_study_is_described(self) -> Self:
        missing = sorted(set(Study) - {Study.ROBUSTNESS, *self.studies})
        if missing:
            raise ValueError(f"studies lacks {missing}")
        for study, settings in self.studies.items():
            for dataset, names in settings.conditions.items():
                unknown = sorted(set(names) - self.known_conditions(dataset))
                if unknown:
                    raise ValueError(f"{study} uses unknown conditions {unknown} of {dataset}")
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
