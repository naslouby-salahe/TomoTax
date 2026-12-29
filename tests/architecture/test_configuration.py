import ast
import re
from typing import cast

import pytest
import yaml

from tests.architecture.analysis.rules import SourceUnit, read_units
from tests.architecture.analysis.source_index import (
    REPOSITORY_ROOT,
    SOURCE_ROOT,
    TYPE_MODULE,
    production_files,
)

CONFIG_FILES = {"project.yaml", "datasets.yaml", "publication.mplstyle"}
CONFIG_MODULE = SOURCE_ROOT / "config.py"
MAKE_TARGETS = {"setup", "data", "check", "test", "smoke", "experiment", "campaign", "results"}


def _targets(makefile: str) -> set[str]:
    return set(re.findall(r"^([a-z]+):", makefile, re.MULTILINE))


def test_the_configuration_folder_holds_only_the_agreed_files() -> None:
    assert {path.name for path in (REPOSITORY_ROOT / "configs").iterdir()} == CONFIG_FILES


def test_the_makefile_offers_every_operation() -> None:
    assert _targets((REPOSITORY_ROOT / "Makefile").read_text("utf-8")) >= MAKE_TARGETS
    assert _targets("setup:\n\tuv sync\n") == {"setup"}


def unused_settings(config: str, consumers: str) -> list[str]:
    fields = {
        item.target.id
        for node in ast.parse(config).body
        if isinstance(node, ast.ClassDef)
        for item in node.body
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
    }
    read = {node.attr for node in ast.walk(ast.parse(consumers)) if isinstance(node, ast.Attribute)}
    return sorted(fields - read)


def test_every_setting_is_read_somewhere() -> None:
    texts = [path.read_text("utf-8") for path in production_files() if path != TYPE_MODULE]
    assert not unused_settings(CONFIG_MODULE.read_text("utf-8"), "\n".join(texts))


def test_an_unread_setting_is_reported() -> None:
    config = "class Settings(Record):\n    used: int\n    forgotten: int\n"
    assert unused_settings(config, "total = settings().used\n") == ["forgotten"]


def repeated_keys(node: yaml.Node | None) -> list[str]:
    if not isinstance(node, yaml.MappingNode):
        return []
    pairs = cast("list[tuple[yaml.ScalarNode, yaml.Node]]", node.value)
    names = [cast("str", key.value) for key, _ in pairs]
    nested = [name for _, value in pairs for name in repeated_keys(value)]
    return [name for name in dict.fromkeys(names) if names.count(name) > 1] + nested


@pytest.mark.parametrize("name", ["project.yaml", "datasets.yaml"])
def test_no_setting_is_written_twice(name: str) -> None:
    text = (REPOSITORY_ROOT / "configs" / name).read_text("utf-8")
    assert not repeated_keys(yaml.compose(text))


def test_a_setting_written_twice_is_reported() -> None:
    assert repeated_keys(yaml.compose("a: {b: 1, b: 2}\n")) == ["b"]


def _config_records() -> frozenset[str]:
    tree = ast.parse((SOURCE_ROOT / "config.py").read_text(encoding="utf-8"))
    return frozenset(node.name for node in tree.body if isinstance(node, ast.ClassDef))


def threaded_config(unit: SourceUnit) -> list[str]:
    records = _config_records()
    found: list[str] = []
    for node in ast.walk(unit.tree):
        if isinstance(node, ast.arg) and node.annotation is not None:
            if records & {
                name.id for name in ast.walk(node.annotation) if isinstance(name, ast.Name)
            }:
                found.append(f"{unit.at(node)} {node.arg} passes configuration; read it instead")
        elif isinstance(node, ast.Name) and node.id == "project_config":
            found.append(f"{unit.at(node)} loads configuration outside the config module")
    return found


def test_configuration_is_read_globally_and_never_passed_around() -> None:
    units = read_units(
        tuple(path for path in production_files() if path.name != "config.py"),
        REPOSITORY_ROOT,
        TYPE_MODULE,
    )
    assert not [finding for unit in units for finding in threaded_config(unit)]


@pytest.mark.parametrize(
    "source",
    [
        "def run(settings: RuntimeSettings) -> None: ...\n",
        "def run(*, config: StudyConfig | None) -> None: ...\n",
        "value = project_config().runtime\n",
    ],
)
def test_threading_or_reloading_configuration_is_rejected(source: str) -> None:
    assert threaded_config(SourceUnit.parse("src/tomotax/example.py", source))
