import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.support.outcomes import small_study
from tests.support.workspace import change_runtime, change_study
from tomotax import cli
from tomotax.cli import app, main
from tomotax.config import project_config, project_config_path
from tomotax.types import Study


def test_main_ends_a_failed_run_with_one_readable_line(monkeypatch: pytest.MonkeyPatch) -> None:
    project_config_path().unlink()
    project_config.cache_clear()
    monkeypatch.setattr(sys, "argv", ["tomotax", "doctor"])
    with pytest.raises(SystemExit, match=r"ConfigurationError: Invalid configuration"):
        main()


def test_a_command_rejects_an_unknown_study_and_a_label_count_in_words() -> None:
    for arguments in (["unheard_of"], ["detection", "--labels", "few"]):
        assert CliRunner().invoke(app, ["experiment", *arguments]).exit_code == 2


@pytest.fixture
def earlier_files() -> tuple[Path, ...]:
    files = (Path("outputs/cache/old.json"), Path("results/detection/old.csv"))
    for path in files:
        path.parent.mkdir(parents=True)
        path.touch()
    return files


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    done: list[str] = []

    def measure(_units: object, study: Study) -> tuple[object, ...]:
        done.append(study)
        return tuple(small_study())

    monkeypatch.setattr(cli, "complete_units", measure)

    def ignore(*_: object) -> None:
        return None

    def publish(study: Study | None) -> None:
        done.append(f"results {study}")

    for name in ("measure_information", "describe_sites", "record_deployments"):
        monkeypatch.setattr(cli, name, ignore)
    for name in ("write_information_table", "write_sites_table", "write_study_tables"):
        monkeypatch.setattr(cli, name, ignore)
    monkeypatch.setattr(cli, "measure_deployments", tuple)
    monkeypatch.setattr(cli, "publish_results", publish)
    return done


def test_a_campaign_preserves_existing_work_and_runs_every_study(
    earlier_files: tuple[Path, ...], steps: list[str]
) -> None:
    change_study("experiments", "seed_group", value="confirmation")
    result = CliRunner().invoke(app, ["campaign"])
    assert result.exit_code == 0, result.output
    assert steps == [*Study, "results None"]
    assert all(path.exists() for path in earlier_files)


def test_a_campaign_refuses_bypassed_fingerprints_and_deletes_nothing(
    earlier_files: tuple[Path, ...], steps: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    change_runtime("fingerprints", value="bypass")
    monkeypatch.setattr(sys, "argv", ["tomotax", "campaign"])
    with pytest.raises(SystemExit, match="strict fingerprints"):
        main()
    assert not steps
    assert all(path.exists() for path in earlier_files)


def test_an_interrupted_campaign_preserves_existing_files(
    earlier_files: tuple[Path, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_units: object, _study: Study) -> tuple[object, ...]:
        raise RuntimeError("experiment interrupted")

    monkeypatch.setattr(cli, "complete_units", fail)
    change_study("experiments", "seed_group", value="confirmation")
    result = CliRunner().invoke(app, ["campaign"])
    assert result.exit_code != 0
    assert all(path.exists() for path in earlier_files)


def test_a_campaign_refuses_development_seeds_and_keeps_existing_files(
    earlier_files: tuple[Path, ...], steps: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["tomotax", "campaign"])
    with pytest.raises(SystemExit, match="confirmation seed group"):
        main()
    assert not steps
    assert all(path.exists() for path in earlier_files)
