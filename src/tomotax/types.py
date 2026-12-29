import math
from collections.abc import Mapping
from enum import IntEnum, StrEnum
from typing import Annotated, ClassVar, NewType, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema

ArrayName = NewType("ArrayName", str)
CategoryName = NewType("CategoryName", str)
ClassName = NewType("ClassName", str)
ConditionName = NewType("ConditionName", str)
CommitId = NewType("CommitId", str)
DeviceName = NewType("DeviceName", str)
DisplayText = NewType("DisplayText", str)
FailureDetail = NewType("FailureDetail", str)
FailureType = NewType("FailureType", str)
FeatureName = NewType("FeatureName", str)
FileDigest = NewType("FileDigest", str)
FileName = NewType("FileName", str)
FigureColor = NewType("FigureColor", str)
GroupName = NewType("GroupName", str)
LineStyle = NewType("LineStyle", str)
MarkerShape = NewType("MarkerShape", str)
OperationName = NewType("OperationName", str)
OriginName = NewType("OriginName", str)
ProcessorName = NewType("ProcessorName", str)
RecordText = NewType("RecordText", str)
SiteName = NewType("SiteName", str)
FigureBytes = NewType("FigureBytes", bytes)
TableText = NewType("TableText", str)
ViewName = NewType("ViewName", str)


class TomoTaxError(Exception):
    pass


class InvalidValueError(TomoTaxError, ValueError):
    pass


class ConfigurationError(TomoTaxError):
    pass


class DataIntegrityError(TomoTaxError):
    pass


class AcceleratorError(TomoTaxError):
    pass


class WorkerLostError(TomoTaxError):
    pass


class FiniteFloat(float):
    lowest: ClassVar[float] = -math.inf
    highest: ClassVar[float] = math.inf

    def __new__(cls, value: float) -> Self:
        if not math.isfinite(value) or not cls.lowest <= value <= cls.highest:
            raise InvalidValueError(f"{cls.__name__} cannot be {value}")
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, _source: type[Self], handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        return core_schema.no_info_after_validator_function(cls, handler(float))


class NonNegativeFloat(FiniteFloat):
    lowest: ClassVar[float] = 0


class PositiveFloat(FiniteFloat):
    lowest: ClassVar[float] = math.ulp(0)


class NonNegativeInt(int):
    lowest: ClassVar[int] = 0

    def __new__(cls, value: int) -> Self:
        if value % 1 or value < cls.lowest:
            raise InvalidValueError(f"{cls.__name__} cannot be {value}")
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, _source: type[Self], handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        return core_schema.no_info_after_validator_function(cls, handler(int))


class PositiveInt(NonNegativeInt):
    lowest: ClassVar[int] = 1


class ByteCount(NonNegativeInt):
    pass


class CallCount(NonNegativeInt):
    pass


class CurveGridCount(PositiveInt):
    lowest: ClassVar[int] = 2


class FlowCount(NonNegativeInt):
    pass


class FileMoment(NonNegativeInt):
    pass


class LogRetention(PositiveInt):
    pass


class DurationSeconds(NonNegativeFloat):
    pass


class IntervalSeconds(PositiveFloat):
    pass


class Gibibytes(NonNegativeFloat):
    pass


class Percent(NonNegativeFloat):
    highest: ClassVar[float] = 100


class ConfidenceSum(NonNegativeFloat):
    pass


class Share(NonNegativeFloat):
    highest: ClassVar[float] = 1


class Seed(NonNegativeInt):
    pass


class SiteCount(PositiveInt):
    pass


class SiteIndex(NonNegativeInt):
    pass


class GroupCount(PositiveInt):
    pass


class LabelCount(PositiveInt):
    pass


class ClassCount(PositiveInt):
    pass


class ClassIndex(NonNegativeInt):
    pass


class CategoryCount(PositiveInt):
    pass


class MapRank(NonNegativeInt):
    pass


class CodeDistance(NonNegativeInt):
    pass


class Tolerance(PositiveFloat):
    pass


class ScaledLimit(PositiveFloat):
    pass


class BinCount(PositiveInt):
    pass


class TreeRounds(PositiveInt):
    pass


class LeafCount(PositiveInt):
    pass


class ThreadCount(PositiveInt):
    pass


class WorkerCount(PositiveInt):
    pass


class MemoryLimitGibibytes(PositiveFloat):
    pass


class LearningRate(PositiveFloat):
    pass


class Kibibytes(NonNegativeFloat):
    pass


class FeatureCount(PositiveInt):
    pass


class LayerWidth(PositiveInt):
    pass


class EpochCount(PositiveInt):
    pass


class WeightDecay(NonNegativeFloat):
    pass


class RoundCount(PositiveInt):
    pass


class BatchSize(PositiveInt):
    pass


class RateFactor(PositiveFloat):
    pass


class ScaleLimit(PositiveFloat):
    pass


class GradientLimit(PositiveFloat):
    pass


class CauchyScale(PositiveFloat):
    pass


class DenominatorFloor(PositiveFloat):
    pass


class SampleCutoff(PositiveInt):
    pass


class PriorStrength(NonNegativeFloat):
    pass


class Proximity(NonNegativeFloat):
    pass


class MarginLoss(PositiveFloat):
    pass


class FoldCount(PositiveInt):
    lowest: ClassVar[int] = 2


class Temperature(PositiveFloat):
    pass


class RegressionStrength(PositiveFloat):
    pass


class IterationCount(PositiveInt):
    pass


class Margin(FiniteFloat):
    pass


class UpdateLength(NonNegativeFloat):
    pass


class LogLoss(NonNegativeFloat):
    pass


class Information(NonNegativeFloat):
    pass


class ItemCount(NonNegativeInt):
    pass


class SolverSteps(PositiveInt):
    pass


class PriorWeight(PositiveFloat):
    pass


class PooledAnswers(PositiveFloat):
    pass


class ShiftPenalty(PositiveFloat):
    pass


class LogRatio(PositiveFloat):
    pass


class ClassWeight(PositiveFloat):
    pass


class UpdateFactor(FiniteFloat):
    pass


class ScaledValue(FiniteFloat):
    pass


class Probability(NonNegativeFloat):
    highest: ClassVar[float] = 1


class Measurement(FiniteFloat):
    pass


class Spread(NonNegativeFloat):
    pass


class MeanRank(PositiveFloat):
    lowest: ClassVar[float] = 1


class CellCount(NonNegativeInt):
    pass


class SeedCount(NonNegativeInt):
    pass


class FamilySize(PositiveInt):
    pass


class ResampleCount(PositiveInt):
    pass


class LatencyMicroseconds(PositiveFloat):
    pass


class FigureLength(PositiveFloat):
    pass


class ScorePoints(PositiveFloat):
    pass


class PanelCount(PositiveInt):
    pass


class Concentration(PositiveFloat):
    pass


class FrozenRecord(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")


class SampleIdentity(FrozenRecord):
    data: Annotated[FileDigest, Field(pattern=r"^[0-9a-f]{64}$")]
    partition: Annotated[FileDigest, Field(pattern=r"^[0-9a-f]{64}$")]


class TestExclusions(FrozenRecord):
    training_overlap: FlowCount
    repeated_input_class: FlowCount


class ScoreReference(FrozenRecord):
    unit: Annotated[FileDigest, Field(pattern=r"^[0-9a-f]{64}$")]
    content: Annotated[FileDigest, Field(pattern=r"^[0-9a-f]{64}$")]
    rows: Annotated[FileDigest, Field(pattern=r"^[0-9a-f]{64}$")]


class LogLevel(IntEnum):
    DEBUG = 10
    INFO = 20
    WARNING = 30
    ERROR = 40


class Unit(IntEnum):
    BYTES_PER_WEIGHT = 4
    BYTES_PER_KIBIBYTE = 1024
    BYTES_PER_GIBIBYTE = 1073741824
    MICROSECONDS_PER_SECOND = 1000000
    DECADE = 10
    POINTS = 100


class Dataset(StrEnum):
    TON_IOT = "ton_iot"
    CICIOT = "ciciot"
    EDGE_IIOT = "edge_iiot"
    NBAIOT = "nbaiot"


class Method(StrEnum):
    TOMOTAX = "tomotax"
    TOMOTAX_TEACHER = "tomotax_teacher"
    TOMOTAX_FULL_DISTRIBUTION = "tomotax_full_distribution"
    TOMOTAX_SPECIALISTS = "tomotax_specialists"
    TOMOTAX_PRIOR_CORRECTED = "tomotax_prior_corrected"
    INFORMATIVE_WEIGHTS = "informative_weights"
    NO_DEFENSE = "no_defense"
    DECLARED_LABEL_MAPS = "declared_label_maps"
    CENTRALIZED_NETWORK = "centralized_network"
    CENTRALIZED_TREES = "centralized_trees"
    STACKING_DISTILLED = "stacking_distilled"
    STACKING = "stacking"
    PRODUCT_OF_EXPERTS = "product_of_experts"
    SELF_DISTILLATION = "self_distillation"
    FEDMT = "fedmt"
    SHARED_REPRESENTATION = "shared_representation"
    LOCAL_NETWORK = "local_network"
    LOCAL_TREES = "local_trees"
    WITH_LABEL_SHIFT = "with_label_shift"
    PEER_HEADS_ONLY = "peer_heads_only"
    WITH_PEER_HEADS = "with_peer_heads"
    NO_LOCAL_TREES = "no_local_trees"
    WITH_SHARED_PROBE = "with_shared_probe"
    NO_CAUCHY_FUSION = "no_cauchy_fusion"
    NO_PRIOR_ADAPTATION = "no_prior_adaptation"
    NO_MAP_REFINEMENT = "no_map_refinement"
    WITH_REPRESENTATION_GATE = "with_representation_gate"
    NO_UPDATE_CLIPPING = "no_update_clipping"
    NO_PRIOR_ADJUSTMENT = "no_prior_adjustment"
    NO_CERTAINTY_WEIGHTS = "no_certainty_weights"
    NO_LABELED_ANCHORS = "no_labeled_anchors"
    SMOOTHED_LABEL_MAP = "smoothed_label_map"
    PRODUCT_COMBINATION = "product_combination"
    NETWORK_STUDENT = "network_student"


class TrainingChange(StrEnum):
    WITH_REPRESENTATION_GATE = "with_representation_gate"
    WITHOUT_UPDATE_CLIPPING = "without_update_clipping"
    WITHOUT_PRIOR_ADJUSTMENT = "without_prior_adjustment"


class SpecialistKind(StrEnum):
    FOREST = "forest"
    BOOSTED = "boosted"


class StudentKind(StrEnum):
    FULL_DISTRIBUTION = "full_distribution"
    TREES = "trees"
    EVEN_WEIGHTS = "even_weights"
    UNLABELED_ONLY = "unlabeled_only"


class Attack(StrEnum):
    RANDOM_LABELS = "random_labels"
    RENAMED_LABELS = "renamed_labels"
    TARGETED_RELABELING = "targeted_relabeling"
    REVERSED_UPDATES = "reversed_updates"
    REGION_BACKDOOR = "region_backdoor"
    TRIGGERED_MALWARE = "triggered_malware"
    ADAPTIVE_PEER = "adaptive_peer"
    COLLUDING_PEERS = "colluding_peers"


class TorchDevice(StrEnum):
    CPU = "cpu"
    CUDA = "cuda"


class DeterministicMode(StrEnum):
    ERROR = "error"


class FingerprintMode(StrEnum):
    STRICT = "strict"
    BYPASS = "bypass"


class Alignment(StrEnum):
    CENTER = "center"


class TreeRole(StrEnum):
    LOCAL = "local"
    PEER = "peer"
    STUDENT = "student"


class TreeParameter(StrEnum):
    OBJECTIVE = "objective"
    CLASSES = "num_class"
    LEARNING_RATE = "learning_rate"
    LEAVES = "num_leaves"
    SMALLEST_LEAF = "min_data_in_leaf"
    COLUMN_SHARE = "feature_fraction"
    SEED = "seed"
    THREADS = "num_threads"
    DETERMINISTIC = "deterministic"
    ROW_WISE = "force_row_wise"
    VERBOSITY = "verbosity"


class ThreadLimit(StrEnum):
    OPENMP = "OMP_NUM_THREADS"
    OPENBLAS = "OPENBLAS_NUM_THREADS"
    MKL = "MKL_NUM_THREADS"


class TreeObjective(StrEnum):
    SOFT_LABELS = "soft_labels"
    MULTICLASS = "multiclass"


class Measure(StrEnum):
    MACRO_F1 = "macro_f1"
    BENIGN_FALSE_POSITIVE_RATE = "benign_false_positive_rate"
    CRITICAL_RECALL = "critical_recall"
    CRITICAL_CALLED_BENIGN = "critical_called_benign"
    CALIBRATION_ERROR = "calibration_error"
    EXCHANGED_KIBIBYTES = "exchanged_kibibytes"


class ClassRole(StrEnum):
    BENIGN = "benign"
    CRITICAL = "critical"
    OTHER = "other_attack"


class TableColumn(StrEnum):
    TEST_TRAINING_OVERLAP_EXCLUDED = "test_training_overlap_excluded"
    TEST_REPEATED_INPUT_CLASS_EXCLUDED = "test_repeated_input_class_excluded"
    THRESHOLD = "threshold"
    TRUE_POSITIVES = "true_positives"
    FALSE_POSITIVES = "false_positives"
    TRUE_NEGATIVES = "true_negatives"
    FALSE_NEGATIVES = "false_negatives"
    TRUE_POSITIVE_RATE = "true_positive_rate"
    FALSE_POSITIVE_RATE = "false_positive_rate"
    PRECISION = "precision"
    CURVE_KIND = "curve_kind"
    CURVE_X = "curve_x"
    CURVE_Y = "curve_y"
    RANK_TARGET = "rank_target"
    POSITIVES = "positives"
    NEGATIVES = "negatives"
    ROC_AUC = "roc_auc"
    AVERAGE_PRECISION = "average_precision"
    SCALING = "scaling_kibibytes"
    POOLING = "pooling_kibibytes"
    PAYLOAD = "total_payload_kibibytes"
    ROLE = "class_role"
    SUPPORT_MIN = "min_test_flows"
    SUPPORT_MAX = "max_test_flows"
    F1_REFERENCE = "reference_f1"
    F1_COMPARATOR = "comparator_f1"
    F1_CHANGE = "f1_change"
    RECALL_CHANGE = "recall_change"
    PRECISION_CHANGE = "precision_change"
    MISSED_CHANGE = "called_benign_change"
    MACRO_CONTRIBUTION = "macro_f1_contribution"
    OMIT_CLASS = "macro_f1_change_without_class_term"
    DATA_DIGEST = "data_digest"
    PARTITION_DIGEST = "partition_digest"
    SCORE_DIGEST = "score_digest"
    DATASET = "dataset"
    LABELS = "labels_per_class"
    CONDITION = "condition"
    METHOD = "method"
    SEED = "seed"
    SEEDS = "seeds"
    MEASURE = "measure"
    MEAN = "mean"
    DEVIATION = "standard_deviation"
    LOWER = "interval_lower"
    UPPER = "interval_upper"
    RANK = "rank"
    CELLS = "cells"
    DATASET_BLOCKS = "dataset_blocks"
    OMIT_DATASET_MIN = "leave_one_dataset_out_min"
    OMIT_DATASET_MAX = "leave_one_dataset_out_max"
    REFERENCE = "reference"
    REFERENCE_CONDITION = "reference_condition"
    COMPARATOR = "comparator"
    COMPARATOR_CONDITION = "comparator_condition"
    REFERENCE_MEAN = "reference_mean"
    COMPARATOR_MEAN = "comparator_mean"
    DIFFERENCE = "difference"
    BETTER = "reference_better"
    WORSE = "reference_worse"
    SIGN_FLIP = "sign_flip_p"
    SIGNED_RANK = "signed_rank_p"
    ADJUSTED_SIGN_FLIP = "sign_flip_p_holm"
    ADJUSTED_SIGNED_RANK = "signed_rank_p_holm"
    FAMILY = "family_size"
    SMALLEST_ADJUSTED = "smallest_reachable_p_holm"
    FINDING = "finding"
    CLEAN_COST = "clean_cost"
    LARGEST_CLEAN_COST = "largest_clean_cost"
    GAIN_OVER_NO_DEFENSE = "gain_over_no_defense"
    GAIN_OVER_WEIGHTS = "gain_over_informative_weights"
    DEFENSE_FINDING = "defense_against_no_defense"
    CHECK_FINDING = "own_model_check_against_weights"
    MODEL_KIBIBYTES = "model_kibibytes"
    SINGLE_FLOW_MICROSECONDS = "single_flow_microseconds"
    BATCHED_FLOW_MICROSECONDS = "batched_flow_microseconds"
    PROCESSOR = "processor"
    CLASS = "class"
    INFORMATION = "information"
    PRIOR_F1 = "prior_f1"
    FUSED_F1 = "fused_f1"
    PEERS = "peers"
    CLASSES = "classes"
    MAP_RANK = "map_rank"
    LOCAL_CELLS = "locally_retained_category_cells"
    DISPLACED_CELLS = "displaced_category_cells"
    COLLISIONS = "identical_peer_codes"
    SMALLEST_DISTANCE = "smallest_code_distance"
    RECOVERABLE_CLASSES = "recoverable_classes"
    UNSHIFTED_GAP = "mixture_gap_without_label_shift"
    BENIGN_SHARE = "benign_test_share"


class CachedStage(StrEnum):
    OUTCOMES = "outcomes"
    EVIDENCE = "evidence"
    DEPLOYMENT = "deployment"
    INFORMATION = "information"


class ScoreField(StrEnum):
    PROBABILITIES = "probabilities"
    CLASSES = "classes"
    ROWS = "rows"
    NAMES = "names"
    SAMPLE = "sample"
    UNIT = "unit"


class Study(StrEnum):
    DETECTION = "detection"
    ROBUSTNESS = "robustness"
    COMPONENTS = "components"
    LABEL_SHIFT = "label_shift"
    TAXONOMIES = "taxonomies"
    PREVALENCE = "prevalence"


class SolverOption(StrEnum):
    MOST_ITERATIONS = "maxiter"
    FEASIBILITY = "primal_feasibility_tolerance"


class SeedGroup(StrEnum):
    DEVELOPMENT = "development"
    CONFIRMATION = "confirmation"


class Condition(StrEnum):
    STANDARD = "standard"


class ConditionPattern(StrEnum):
    ATTACKED = r"(?P<attack>.+), (?P<dishonest>\d+) of (?P<peers>\d+) peers"


class Defense(StrEnum):
    NONE = "none"
    WEIGHTS = "weights"
    WEIGHTS_AND_CHECK = "weights_and_check"


class Finding(StrEnum):
    BETTER = "better"
    WORSE = "worse"
    NOT_SHOWN = "not_shown"
    UNREACHABLE = "too_few_datasets"


class CostFinding(StrEnum):
    WITHIN_LIMIT = "within_limit"
    ABOVE_LIMIT = "above_limit"


class FusionMode(StrEnum):
    STANDARD = "standard"
    CAUCHY = "cauchy"


class EvidenceSource(StrEnum):
    TREES = "trees"
    SHARED = "shared"


class PriorMode(StrEnum):
    RAW = "raw"
    SELF_DISTILLED = "self_distilled"


class MapRefinement(StrEnum):
    NONE = "none"
    TRUST_WEIGHTED_EM = "trust_weighted_em"


class EvidencePart(StrEnum):
    LABELED = "labeled"
    UNLABELED = "unlabeled"
    TEST = "test"
    EMBEDDINGS = "embeddings"
    PEER_HEAD = "peer_head"
    PEER_TREES = "peer_trees"
    ROUND_TRAFFIC = "round_traffic"
    HEADS_SIZE = "heads_size"
    TREES_SIZE = "trees_size"
    PROBED = "probed"
    GROWN = "grown"
    OWN_FLOWS = "own_flows"


class FlowPart(StrEnum):
    MEASURES = "measures"
    CATEGORIES = "categories"
    CLASSES = "classes"
    ORIGINS = "origins"


class RandomStream(StrEnum):
    ROLES = "roles"
    RECIPIENT_LABELS = "recipient_labels"
    PEER_FLOWS = "peer_flows"
    RECORDED_FLOWS = "recorded_flows"
    TEST_RECORDINGS = "test_recordings"
    ATTACK = "attack"
    CLASS_MIX = "class_mix"
    UNLABELED_PREVALENCE = "unlabeled_prevalence"
    TEST_PREVALENCE = "test_prevalence"


class TonIotColumn(StrEnum):
    CLASS = "type"


class EdgeIiotColumn(StrEnum):
    CLASS = "Attack_type"


class CapturePeriod(StrEnum):
    TRAINING = "training"
    TEST = "test"


class SourcePattern(StrEnum):
    PYTHON = "*.py"
    RUN_LOG = "*.jsonl"
    RECORDING = "*.csv"
    ARRAYS = "*.npz"


class ProcessorDescription(StrEnum):
    LISTING = "/proc/cpuinfo"
    MODEL = "model name"
    SEPARATOR = ":"
    UNKNOWN = "unknown processor"


class LoggerName(StrEnum):
    APPLICATION = "tomotax"


class LogFileFormat(StrEnum):
    RUN_STAMP = "%Y%m%dT%H%M%S%fZ.jsonl"


class LogVerbosity(StrEnum):
    INFO = "info"
    DEBUG = "debug"


class LogEvent(StrEnum):
    OPERATION_STARTED = "operation_started"
    OPERATION_FINISHED = "operation_finished"
    OPERATION_FAILED = "operation_failed"
    RUN_STARTED = "run_started"
    TIMING = "operation_timing"
    RUN_FINISHED = "run_finished"
    PROGRESS = "progress"
    WORKER_LOGS_ENDED = "worker_logs_ended"
    RESOURCE_SAMPLE = "resource_sample"
    RESOURCE_SUMMARY = "resource_summary"
    RESOURCE_UNREADABLE = "resource_unreadable"
    DATASET_PREPARED = "dataset_prepared"
    UNDEFINED_FLOWS_LEFT_OUT = "undefined_flows_left_out"
    PREPARED_DATA_UNREADABLE = "prepared_data_unreadable"
    RESULT_REUSED = "result_reused"
    RESULT_MISSING = "result_missing"
    COMMIT_UNKNOWN = "commit_unknown"
    RESULT_UNREADABLE = "result_unreadable"
    PUBLICATION_INVENTORY_MISSING = "publication_inventory_missing"
    DEVICE_SELECTED = "device_selected"
    METHOD_MEASURED = "method_measured"


class LogField(StrEnum):
    OPERATION = "operation"
    SECONDS = "seconds"
    FAILURE_TYPE = "failure_type"
    DETAIL = "detail"
    DONE = "done"
    PLANNED = "planned"
    CALLS = "calls"
    COMMIT = "commit"
    CODE = "code"
    FINGERPRINTS = "fingerprints"
    STUDY_CONFIG = "study_config"
    RUNTIME_CONFIG = "runtime_config"
    CPU_PERCENT = "cpu_percent"
    MEMORY_GIB = "memory_gib"
    SYSTEM_MEMORY_PERCENT = "system_memory_percent"
    DATASET = "dataset"
    FLOWS = "flows"
    KEY = "key"
    DEVICE = "device"
    METHOD = "method"
    LABELS = "labels"
    SEED = "seed"
    MACRO_F1 = "macro_f1"


class LogTimestampFormat(StrEnum):
    ISO = "iso"


class DirectoryName(StrEnum):
    CONFIGS = "configs"
    LOCAL_CACHE = ".cache"
    DATA = "data"
    RAW = "raw"
    OUTPUTS = "outputs"
    LOGS = "logs"
    REPORTS = "reports"
    PREPARED = "prepared"
    DATASETS = "datasets"
    LEARNING = "learning"
    FEDERATION = "federation"
    RUNTIME = "runtime"
    CACHE = "cache"
    TABLES = "tables"
    STUDIES = "studies"
    RESULTS = "results"
    SCORES = "scores"
    REPORTING = "reporting"


class ArtifactName(StrEnum):
    PROJECT_CONFIG = "project.yaml"
    DATASETS_CONFIG = "datasets.yaml"
    FIGURE_STYLE = "publication.mplstyle"
    ATTACKS = "attacks.py"
    DOCTOR_REPORT = "doctor.json"
    PUBLICATION_LOCK = "publication.lock"
    PARTIAL_SUFFIX = ".partial"
    RECORD_SUFFIX = ".json"
    ARRAYS_SUFFIX = ".npz"
    LOADER_SUFFIX = ".py"
    SHARED_LOADER = "flows.py"
    COMMAND_LINE = "cli.py"
    RUNS_TABLE_SUFFIX = "_runs.csv"
    SUMMARY_TABLE_SUFFIX = "_summary.csv"
    DEPLOYMENT_RECORD = "deployment.json"
    INFORMATION_TABLE_SUFFIX = "_information.csv"
    SITES_TABLE_SUFFIX = "_sites.csv"


class PublishedFile(StrEnum):
    OPERATING_POINTS = "operating_points.csv"
    RANK_CURVES = "ranking_curves.csv"
    RANKING = "ranking.csv"
    CLASS_EFFECTS = "class_effects.csv"
    CLASS_EFFECTS_LATEX = "class_effects.tex"
    RUNS = "runs.csv"
    SUMMARY = "summary.csv"
    SUMMARY_LATEX = "summary.tex"
    OVERVIEW = "overview.csv"
    OVERVIEW_LATEX = "overview.tex"
    COMPARISONS = "comparisons.csv"
    COMPARISONS_LATEX = "comparisons.tex"
    CELL_DIFFERENCES = "cell_differences.csv"
    CONDITION_CHANGES = "condition_changes.csv"
    CONDITION_CHANGES_LATEX = "condition_changes.tex"
    DEFENSE = "defense.csv"
    DEFENSE_LATEX = "defense.tex"
    DEPLOYMENT = "deployment.csv"
    DEPLOYMENT_LATEX = "deployment.tex"
    PROVENANCE = "provenance.json"


class VectorFormat(StrEnum):
    PDF = "pdf"
    SVG = "svg"


class FigureName(StrEnum):
    RANK_ROC = "ranking_roc"
    RANK_PR = "ranking_precision_recall"
    LABELS = "macro_f1_by_labels"
    FALSE_POSITIVES = "macro_f1_against_benign_false_positives"
    GAINS = "gains_by_cell"
    CONDITIONS = "macro_f1_by_condition"
    ATTACKS = "attacks"


class CurveDensity(StrEnum):
    SPARSE = "sparse"
    DENSE = "dense"


class RankCurveKind(StrEnum):
    ROC = "roc"
    PRECISION_RECALL_ENVELOPE = "precision_recall_envelope"


class TableMark(StrEnum):
    NEW_LINE = "\n"
    WORD_BREAK = "_"
    SPACE = " "
    EMPTY = ""


class LatexMark(StrEnum):
    COLUMN = " & "
    ROW_END = r" \\"
    LINE_END = "\n"
    SPECIAL = "%&#_{}"
    PLUS_MINUS = "±"
    MATH_PLUS_MINUS = r"$\pm$"


class TextEncoding(StrEnum):
    UTF8 = "utf-8"


class DigestAlgorithm(StrEnum):
    SHA256 = "sha256"


type LogFields = Mapping[
    LogField,
    OperationName
    | DurationSeconds
    | FailureType
    | FailureDetail
    | CallCount
    | Percent
    | Gibibytes
    | ItemCount
    | FileDigest
    | CommitId
    | Dataset
    | DeviceName
    | FingerprintMode
    | FlowCount
    | Method
    | LabelCount
    | Seed
    | Share,
]
type TableValue = (
    FiniteFloat
    | NonNegativeInt
    | TableText
    | DisplayText
    | ClassName
    | ConditionName
    | FileDigest
    | ProcessorName
    | StrEnum
    | None
)
type TableRow = Mapping[TableColumn | Measure, TableValue]
type ResourceReading = dict[LogField, Percent | Gibibytes]

type StoredArray = NDArray[np.generic]
type MeasureMatrix = NDArray[np.float32]
type CategoryCodes = NDArray[np.int64]
type ClassVector = NDArray[np.int64]
type OriginVector = NDArray[np.int64]
type FeatureTotals = NDArray[np.float64]
type ValueCounts = NDArray[np.int64]
type RowIndices = NDArray[np.int64]
type FlowIdentity = NDArray[np.int64]
type GroupVector = NDArray[np.int64]
type FlowMatrix = NDArray[np.float32]
type LabelMap = NDArray[np.float64]
type SampleWeights = NDArray[np.float64]
type Probabilities = NDArray[np.float64]
type ConfusionCounts = NDArray[np.int64]
type MeasureVector = NDArray[np.float64]
type EmbeddingMatrix = NDArray[np.float64]
type ScoreMatrix = NDArray[np.float64]
type ClassRatios = NDArray[np.float64]
type ClassShares = NDArray[np.float64]
type Disagreements = NDArray[np.float64]
type TrustVector = NDArray[np.float64]
type FlowMask = NDArray[np.bool_]
type SeedValues = NDArray[np.float64]
type ResampleWeights = NDArray[np.float64]
