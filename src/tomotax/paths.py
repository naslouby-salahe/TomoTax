import os
from datetime import datetime
from pathlib import Path

from tomotax.config import DeviceDatasetSettings, study_config
from tomotax.types import (
    ArtifactName,
    CachedStage,
    ClassName,
    ConditionName,
    Dataset,
    DirectoryName,
    FigureName,
    FileDigest,
    FileName,
    GitRecord,
    LogFileFormat,
    OriginName,
    PublishedFile,
    SourcePattern,
    Study,
    TableMark,
    VectorFormat,
)


def raw_source(dataset: Dataset) -> Path:
    return Path(DirectoryName.DATA) / DirectoryName.RAW / study_config().datasets[dataset].source


def recorded_files(dataset: Dataset, name: ClassName) -> tuple[Path, ...]:
    return tuple(sorted((raw_source(dataset) / name).glob(SourcePattern.RECORDING)))


def capture_path(dataset: Dataset, device: OriginName, capture: FileName) -> Path:
    return raw_source(dataset) / device / capture


def raw_files(dataset: Dataset) -> tuple[Path, ...]:
    settings = study_config().datasets[dataset]
    if isinstance(settings, DeviceDatasetSettings):
        return tuple(
            capture_path(dataset, device, settings.captures[name])
            for device in (*settings.recipients, *settings.partial_devices)
            for name in settings.classes_on(device)
        )
    if settings.recordings is None:
        return (raw_source(dataset),)
    return tuple(
        path for name in settings.recordings.classes for path in recorded_files(dataset, name)
    )


def prepared_arrays_path(dataset: Dataset) -> Path:
    name = f"{dataset}{ArtifactName.ARRAYS_SUFFIX}"
    return Path(DirectoryName.DATA) / DirectoryName.PREPARED / name


def prepared_manifest_path(dataset: Dataset) -> Path:
    return prepared_arrays_path(dataset).with_suffix(ArtifactName.RECORD_SUFFIX)


def loader_source_files(dataset: Dataset) -> dict[FileName, Path]:
    folder = Path(__file__).parent / DirectoryName.DATASETS
    names = (
        FileName(f"{dataset}{ArtifactName.LOADER_SUFFIX}"),
        FileName(ArtifactName.SHARED_LOADER),
    )
    return {name: folder / name for name in names}


def training_source_files() -> dict[FileName, Path]:
    folders = {
        DirectoryName.DATASETS,
        DirectoryName.LEARNING,
        DirectoryName.FEDERATION,
        DirectoryName.RUNTIME,
    }
    files = every_source_file()
    return {name: path for name, path in files.items() if path.parent.name in folders}


def measurement_source_files() -> dict[FileName, Path]:
    root = Path(__file__).parent
    left_out = {root / DirectoryName.REPORTING, root / ArtifactName.COMMAND_LINE}
    return {
        name: path
        for name, path in every_source_file().items()
        if left_out.isdisjoint({path, *path.parents})
    }


def attack_source_files() -> dict[FileName, Path]:
    files = every_source_file()
    return {name: path for name, path in files.items() if path.parent.name == DirectoryName.ATTACKS}


def cached_arrays_path(kind: CachedStage, key: FileDigest) -> Path:
    return cached_record_path(kind, key).with_suffix(ArtifactName.ARRAYS_SUFFIX)


def cached_arrays() -> tuple[Path, ...]:
    folder = Path(DirectoryName.OUTPUTS) / DirectoryName.CACHE / CachedStage.EVIDENCE
    return tuple(folder.glob(SourcePattern.ARRAYS))


def cached_record_path(kind: CachedStage, key: FileDigest) -> Path:
    name = f"{key}{ArtifactName.RECORD_SUFFIX}"
    return Path(DirectoryName.OUTPUTS) / DirectoryName.CACHE / kind / name


def runs_table_path(study: Study) -> Path:
    name = f"{study}{ArtifactName.RUNS_TABLE_SUFFIX}"
    return Path(DirectoryName.OUTPUTS) / DirectoryName.TABLES / name


def summary_table_path(study: Study) -> Path:
    name = f"{study}{ArtifactName.SUMMARY_TABLE_SUFFIX}"
    return Path(DirectoryName.OUTPUTS) / DirectoryName.TABLES / name


def study_record_path(study: Study) -> Path:
    name = f"{study}{ArtifactName.RECORD_SUFFIX}"
    return Path(DirectoryName.OUTPUTS) / DirectoryName.STUDIES / name


def deployment_record_path() -> Path:
    return Path(DirectoryName.OUTPUTS) / DirectoryName.STUDIES / ArtifactName.DEPLOYMENT_RECORD


def published_folder(study: Study) -> Path:
    return Path(DirectoryName.RESULTS) / study


def published_file(study: Study, name: PublishedFile) -> Path:
    return published_folder(study) / name


def figure_file(name: FigureName, subject: ConditionName | Dataset) -> FileName:
    return FileName(f"{name}_{subject.replace(TableMark.SPACE, TableMark.WORD_BREAK)}")


def published_figure(study: Study, name: FileName) -> Path:
    return published_folder(study) / f"{name}{ArtifactName.FIGURE_SUFFIX}"


def chart_source(folder: Path) -> Path:
    return folder / ArtifactName.CHART_SOURCE


def vector_path(source: Path, extension: VectorFormat) -> Path:
    return source.with_suffix(extension)


def _figure_names() -> set[FileName]:
    conditions = {key for dataset in Dataset for key in study_config().known_conditions(dataset)}
    cohorts = study_config().robustness.cohorts.values()
    conditions.update(ConditionName(f"{item.peers} peers") for group in cohorts for item in group)
    curves = (FigureName.LABELS, FigureName.GAINS, FigureName.FALSE_POSITIVES)
    figures = {figure_file(name, key) for name in curves for key in conditions}
    figures.update(figure_file(FigureName.ATTACKS, dataset) for dataset in Dataset)
    figures.add(FileName(FigureName.CONDITIONS))
    return figures


def publication_files(study: Study) -> set[Path]:
    paths = {
        published_file(study, name) for name in PublishedFile if name != PublishedFile.PROVENANCE
    }
    figures = {published_figure(study, name) for name in _figure_names()}
    paths.update(figures)
    paths.update(vector_path(path, extension) for path in figures for extension in VectorFormat)
    return {path for path in paths if path.is_file() or path.is_symlink()}


def information_table_path(study: Study) -> Path:
    name = f"{study}{ArtifactName.INFORMATION_TABLE_SUFFIX}"
    return Path(DirectoryName.OUTPUTS) / DirectoryName.TABLES / name


def sites_table_path(study: Study) -> Path:
    name = f"{study}{ArtifactName.SITES_TABLE_SUFFIX}"
    return Path(DirectoryName.OUTPUTS) / DirectoryName.TABLES / name


def doctor_report_path() -> Path:
    return Path(DirectoryName.OUTPUTS) / DirectoryName.REPORTS / ArtifactName.DOCTOR_REPORT


def partial_path(target: Path) -> Path:
    return target.with_name(f"{target.name}.{os.getpid()}{ArtifactName.PARTIAL_SUFFIX}")


def run_log_directory() -> Path:
    return Path(DirectoryName.OUTPUTS) / DirectoryName.LOGS


def run_log_path(started: datetime) -> Path:
    return run_log_directory() / started.strftime(LogFileFormat.RUN_STAMP)


def git_file(name: FileName | GitRecord) -> Path:
    return Path(DirectoryName.GIT) / name


def every_source_file() -> dict[FileName, Path]:
    root = Path(__file__).parent
    return {
        FileName(module.relative_to(root).as_posix()): module
        for module in sorted(root.rglob(SourcePattern.PYTHON))
    }
