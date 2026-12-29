import os
from dataclasses import dataclass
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
    LogFileFormat,
    OriginName,
    PublishedFile,
    SourcePattern,
    Study,
    TableMark,
)


@dataclass(frozen=True, slots=True)
class SourceFile:
    name: FileName
    path: Path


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


def every_source_file() -> tuple[SourceFile, ...]:
    root = Path(__file__).parent
    return tuple(
        SourceFile(FileName(path.relative_to(root).as_posix()), path)
        for path in sorted(root.rglob(SourcePattern.PYTHON))
    )


def loader_source_files(dataset: Dataset) -> tuple[SourceFile, ...]:
    names = {f"{dataset}{ArtifactName.LOADER_SUFFIX}", ArtifactName.SHARED_LOADER}
    return tuple(file for file in every_source_file() if file.path.name in names)


def training_source_files() -> tuple[SourceFile, ...]:
    folders = {
        DirectoryName.DATASETS,
        DirectoryName.LEARNING,
        DirectoryName.FEDERATION,
        DirectoryName.RUNTIME,
    }
    return tuple(
        file
        for file in every_source_file()
        if folders.intersection(Path(file.name).parts) and file.path.name != ArtifactName.ATTACKS
    )


def measurement_source_files() -> tuple[SourceFile, ...]:
    return tuple(
        file
        for file in every_source_file()
        if file.path.name != ArtifactName.COMMAND_LINE
        and file.path.parent.name != DirectoryName.REPORTING
    )


def attack_source_files() -> tuple[SourceFile, ...]:
    return tuple(file for file in every_source_file() if file.path.name == ArtifactName.ATTACKS)


def cached_arrays_path(kind: CachedStage, key: FileDigest) -> Path:
    return cached_record_path(kind, key).with_suffix(ArtifactName.ARRAYS_SUFFIX)


def cached_arrays() -> tuple[Path, ...]:
    folder = outputs_directory() / DirectoryName.CACHE / CachedStage.EVIDENCE
    return tuple(folder.glob(SourcePattern.ARRAYS))


def score_archive_path(content: FileDigest) -> Path:
    name = f"{content}{ArtifactName.ARRAYS_SUFFIX}"
    return outputs_directory() / DirectoryName.SCORES / name


def cached_record_path(kind: CachedStage, key: FileDigest) -> Path:
    name = f"{key}{ArtifactName.RECORD_SUFFIX}"
    return outputs_directory() / DirectoryName.CACHE / kind / name


def runs_table_path(study: Study) -> Path:
    name = f"{study}{ArtifactName.RUNS_TABLE_SUFFIX}"
    return outputs_directory() / DirectoryName.TABLES / name


def summary_table_path(study: Study) -> Path:
    name = f"{study}{ArtifactName.SUMMARY_TABLE_SUFFIX}"
    return outputs_directory() / DirectoryName.TABLES / name


def study_record_path(study: Study) -> Path:
    name = f"{study}{ArtifactName.RECORD_SUFFIX}"
    return outputs_directory() / DirectoryName.STUDIES / name


def deployment_record_path() -> Path:
    return outputs_directory() / DirectoryName.STUDIES / ArtifactName.DEPLOYMENT_RECORD


def outputs_directory() -> Path:
    return Path(DirectoryName.OUTPUTS)


def results_directory() -> Path:
    return Path(DirectoryName.RESULTS)


def publication_lock_path() -> Path:
    return Path(DirectoryName.LOCAL_CACHE) / ArtifactName.PUBLICATION_LOCK


def published_folder(study: Study) -> Path:
    return results_directory() / study


def published_file(folder: Path, name: PublishedFile | FileName) -> Path:
    return folder / name


def staged_folder(folder: Path, target: Path) -> Path:
    return folder / target.name


def figure_file(name: FigureName, subject: ConditionName | Dataset) -> FileName:
    return FileName(f"{name}_{subject.replace(TableMark.SPACE, TableMark.WORD_BREAK)}")


def figure_style_path() -> Path:
    return Path(DirectoryName.CONFIGS) / ArtifactName.FIGURE_STYLE


def information_table_path(study: Study) -> Path:
    name = f"{study}{ArtifactName.INFORMATION_TABLE_SUFFIX}"
    return outputs_directory() / DirectoryName.TABLES / name


def sites_table_path(study: Study) -> Path:
    name = f"{study}{ArtifactName.SITES_TABLE_SUFFIX}"
    return outputs_directory() / DirectoryName.TABLES / name


def doctor_report_path() -> Path:
    return outputs_directory() / DirectoryName.REPORTS / ArtifactName.DOCTOR_REPORT


def partial_path(target: Path) -> Path:
    return target.with_name(f"{target.name}.{os.getpid()}{ArtifactName.PARTIAL_SUFFIX}")


def partial_folders(target: Path) -> tuple[Path, ...]:
    pattern = f"{target.name}.*{ArtifactName.PARTIAL_SUFFIX}"
    return tuple(sorted(target.parent.glob(pattern)))


def run_log_directory() -> Path:
    return outputs_directory() / DirectoryName.LOGS


def run_log_path(started: datetime) -> Path:
    return run_log_directory() / started.strftime(LogFileFormat.RUN_STAMP)
